"""Benchmark actual five-lane contacts and carriage travel on held-out charts."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .charts import TEST_TEMPOS
from .dynamics import Dynamics, Factors
from .evaluate import flick_failure, require
from .mobile_charts import MOBILE_STAGES, mobile_chart
from .mobile_control import MobilePolicy
from .mobile_holdout import relay_chart
from .model import FINGERS, MOBILE_LANE_COUNT, SLIDE_LIMIT
from .play import Game, PARAMETERS, SCRIPT_WEIGHTS
from .train import MOBILE_CHECKPOINT, load_policy, save


TEST_SEED = 3_104_600


def measure(game, chart, policy, *, contact=True):
    game.reset(chart, contact=contact)
    last_x = float(game.data.qpos[game.slide_qpos])
    zone = 1
    crossings = loaded_shifts = 0
    path = 0.
    while not game.done:
        target = game.data.ctrl[game.slide_actuator]
        loaded = max(game.lanes) >= 0
        game.step(policy)
        loaded_shifts += int(loaded and target != game.data.ctrl[game.slide_actuator])
        x = float(game.data.qpos[game.slide_qpos])
        path += abs(x - last_x)
        last_x = x
        if abs(x) >= .008 and (1 if x > 0 else -1) != zone:
            zone = -zone
            crossings += 1
    judge = game.judge
    hits = [0] * chart.lane_count
    notes = [0] * chart.lane_count
    fingers = [set() for _ in range(chart.lane_count)]
    failures = Counter()
    for result in judge.results:
        note = chart.notes[result.index]
        tile = chart.lane_count - 1 - note.lane
        notes[tile] += 1
        if result.outcome == "hit":
            hits[tile] += 1
            fingers[tile].add(FINGERS[result.finger])
        else:
            failure = flick_failure(note, result) if note.kind == "flick" else f"{note.kind}/{result.outcome}"
            failures[failure] += 1
    return {**judge.score.record(), "notes": len(chart.notes), "tile_hits": hits, "tile_notes": notes,
            "tile_fingers": [sorted(names) for names in fingers], "failures": dict(failures),
            "touches": len(judge.touches), "crossings": crossings, "slide_path_mm": round(1000 * path, 3),
            "slide_range_mm": [round(1000 * x, 3) for x in (game.slide_min, game.slide_max)],
            "loaded_shifts": loaded_shifts, "abs_timing_error_sum_ms": float(sum(abs(e) for e in judge.score.errors_ms))}


def summarize(rows):
    totals = {field: sum(row[field] for row in rows) for field in (
        "hits", "notes", "extra_touches", "broken_holds", "failed_flicks", "crossings", "loaded_shifts",
    )}
    totals["timing_mae_ms"] = round(sum(row["abs_timing_error_sum_ms"] for row in rows) / max(totals["hits"], 1), 3)
    totals["tile_hits"] = [sum(values) for values in zip(*(row["tile_hits"] for row in rows), strict=True)]
    totals["tile_notes"] = [sum(values) for values in zip(*(row["tile_notes"] for row in rows), strict=True)]
    failures = Counter()
    for row in rows:
        failures.update(row["failures"])
    totals["failures"] = dict(failures)
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, action="append")
    parser.add_argument("--per-tempo", type=int, default=6)
    parser.add_argument("--seed", type=int, default=TEST_SEED)
    parser.add_argument("--perturb", action="store_true", help="Include a high-friction soft-wrist condition")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.per_tempo < 1 or args.seed < 0:
        parser.error("Use at least one chart per tempo and a nonnegative seed.")
    paths = args.checkpoint or [MOBILE_CHECKPOINT]
    game = Game(MOBILE_LANE_COUNT)
    dynamics = Dynamics(game)
    source = json.loads(Path(__file__).with_name("checkpoint_precision.json").read_text())
    warm_weights = [source["parameters"][name] for name in PARAMETERS]
    policies = {"scripted": MobilePolicy(SCRIPT_WEIGHTS),
                "warm": MobilePolicy(warm_weights).configure_flicks(source["motion"])}
    controls = {}
    for index, path in enumerate(paths):
        policy = load_policy(path)
        require(isinstance(policy, MobilePolicy), "Evaluate with a five-lane checkpoint.")
        name = "trained" if len(paths) == 1 else f"trained_{index + 1}"
        policies[name] = policy
        launch = MOBILE_STAGES["sweep"]
        nominal = measure(game, launch, policy)
        disabled = measure(game, launch, policy, contact=False)
        parked = load_policy(path)
        parked.move = False
        stationary = measure(game, launch, parked)
        require(nominal["hits"] == nominal["notes"] and nominal["extra_touches"] == 0
                and min(nominal["tile_hits"]) > 0 and nominal["crossings"] > 0,
                "The mobile checkpoint must clear Crossfade and hit each tile.")
        require(max(map(abs, nominal["slide_range_mm"])) <= SLIDE_LIMIT * 1000
                and nominal["loaded_shifts"] == 0, "Crossfade exceeded the travel envelope or shifted with a loaded tip.")
        require(disabled["hits"] == 0 and disabled["touches"] == 0 and disabled["crossings"] > 0,
                "Carriage motion must continue with panel contact disabled, without producing any hits.")
        require(stationary["tile_hits"][0] == 0 and stationary["crossings"] == 0 and stationary["hits"] < nominal["hits"],
                "The parked carriage must leave tile one out of reach.")
        controls[name] = {"checkpoint": str(path), "crossfade": nominal, "contact_disabled": disabled, "parked": stationary}
        print(f"{name} Crossfade {nominal['hits']}/{nominal['notes']}, parked {stationary['hits']}/{stationary['notes']}, "
              f"contact disabled {disabled['hits']}/{disabled['notes']}, range {nominal['slide_range_mm']} mm", flush=True)

    conditions = {"nominal": Factors()}
    if args.perturb:
        conditions["grippy_soft"] = Factors(friction=1.25, wrist_stiffness=.8)
    rows = []
    for condition, factors in conditions.items():
        dynamics.apply(factors)
        for family, generator in enumerate((mobile_chart, relay_chart)):
            for bpm in TEST_TEMPOS:
                for trial in range(args.per_tempo):
                    seed = args.seed + family * 1_000_000 + 1000 * bpm + trial
                    chart = generator(np.random.default_rng(seed), bpm)
                    for name, policy in policies.items():
                        rows.append({"condition": condition, "family": generator.__name__, "bpm": bpm,
                                     "seed": seed, "policy": name, **measure(game, chart, policy)})
    report = {"seed_base": args.seed, "per_tempo": args.per_tempo, "controls": controls, "rows": rows}
    report["summary"] = {key: {policy: summarize([row for row in rows if row["condition"] == key and row["policy"] == policy])
                               for policy in policies} for key in conditions}
    report["by_tempo"] = {key: {str(bpm): {policy: summarize([row for row in rows if row["condition"] == key
                                                              and row["policy"] == policy and row["bpm"] == bpm])
                                          for policy in policies} for bpm in TEST_TEMPOS} for key in conditions}
    for condition, scores in report["summary"].items():
        for policy, entry in scores.items():
            print(f"{condition} {policy} {entry['hits']}/{entry['notes']} hits, "
                  f"{entry['extra_touches']} extra, {entry['broken_holds']} broken holds, {entry['timing_mae_ms']} ms MAE")
    if args.output:
        save(args.output, report)


if __name__ == "__main__":
    main()
