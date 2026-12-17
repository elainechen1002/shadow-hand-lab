"""Benchmark actual five-lane contacts and carriage travel on held-out charts."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import shlex
import sys

import mujoco
import numpy as np

from .charts import TEST_TEMPOS
from .dynamics import Dynamics, Factors
from .evaluate import flick_failure, require
from .experiments.mechanics_bank import load_journal
from .experiments.tangent_feedback import TangentFeedback
from .mobile_charts import MOBILE_STAGES, mobile_chart
from .mobile_control import MobilePolicy
from .mobile_holdout import (bridge_chart, counterstep_chart, medley_chart, quartet_chart, relay_chart,
                             span_chart, sprint_chart, transfer_chart, wide_chart)
from .model import FINGERS, MOBILE_LANE_COUNT, SLIDE_LIMIT
from .play import Game, PARAMETERS, SCRIPT_WEIGHTS
from .train import MOBILE_CHECKPOINT, load_policy, save


TEST_SEED = 3_104_600
GENERATORS = {chart.__name__: chart for chart in (
    mobile_chart, relay_chart, sprint_chart, wide_chart, quartet_chart, span_chart, transfer_chart,
    bridge_chart, counterstep_chart, medley_chart,
)}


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
    outer_taps = {}
    tap_groups = {}
    outer_flicks = [[], []]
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
        if note.kind == "tap" and tile in (0, chart.lane_count - 1):
            outer_taps.setdefault(note.time, []).append(result.timing_ms if result.outcome == "hit" else None)
        if note.kind == "tap":
            tap_groups.setdefault(note.time, []).append(result.timing_ms if result.outcome == "hit" else None)
        if note.kind == "flick" and tile in (0, chart.lane_count - 1):
            outer_flicks[int(tile != 0)].append((note.time, result.outcome == "hit"))
    pairs = [errors for errors in outer_taps.values() if len(errors) == 2]
    onset_gaps = [abs(first - second) for first, second in pairs if first is not None and second is not None]
    quartets = [errors for errors in tap_groups.values() if len(errors) == 4]
    quartet_gaps = [max(errors) - min(errors) for errors in quartets if None not in errors]
    flick_pairs = [(first[1], second[1]) for first in outer_flicks[0] for second in outer_flicks[1]
                   if abs(first[0] - second[0]) <= .060]
    return {**judge.score.record(), "notes": len(chart.notes), "tile_hits": hits, "tile_notes": notes,
            "tile_fingers": [sorted(names) for names in fingers], "failures": dict(failures),
            "touches": len(judge.touches), "crossings": crossings, "slide_path_mm": round(1000 * path, 3),
            "slide_range_mm": [round(1000 * x, 3) for x in (game.slide_min, game.slide_max)],
            "loaded_shifts": loaded_shifts, "abs_timing_error_sum_ms": float(sum(abs(e) for e in judge.score.errors_ms)),
            "outer_chords": len(pairs), "outer_chords_hit": len(onset_gaps),
            "outer_chord_max_gap_ms": round(max(onset_gaps), 3) if onset_gaps else None,
            "quartets": len(quartets), "quartets_hit": len(quartet_gaps),
            "quartet_max_gap_ms": round(max(quartet_gaps), 3) if quartet_gaps else None,
            "outer_flick_pairs": len(flick_pairs), "outer_flick_pairs_hit": sum(first and second for first, second in flick_pairs),
            "mujoco_warnings": {mujoco.mjtWarning(index).name: int(count)
                                for index, count in enumerate(game.data.warning.number) if count}}


def summarize(rows):
    totals = {field: sum(row[field] for row in rows) for field in (
        "hits", "notes", "extra_touches", "broken_holds", "failed_flicks", "crossings", "loaded_shifts",
        "outer_chords", "outer_chords_hit", "quartets", "quartets_hit", "outer_flick_pairs", "outer_flick_pairs_hit",
    )}
    totals["timing_mae_ms"] = round(sum(row["abs_timing_error_sum_ms"] for row in rows) / max(totals["hits"], 1), 3)
    totals["tile_hits"] = [sum(values) for values in zip(*(row["tile_hits"] for row in rows), strict=True)]
    totals["tile_notes"] = [sum(values) for values in zip(*(row["tile_notes"] for row in rows), strict=True)]
    totals["outer_chord_max_gap_ms"] = max((row["outer_chord_max_gap_ms"] for row in rows
                                             if row["outer_chord_max_gap_ms"] is not None), default=None)
    totals["quartet_max_gap_ms"] = max((row["quartet_max_gap_ms"] for row in rows
                                        if row["quartet_max_gap_ms"] is not None), default=None)
    failures = Counter()
    warnings = Counter()
    for row in rows:
        failures.update(row["failures"])
        warnings.update(row.get("mujoco_warnings", {}))
    totals["failures"] = dict(failures)
    totals["mujoco_warnings"] = dict(warnings)
    return totals


class Bench:
    def __init__(self, paths, names, conditions, motion_matched_script, tangent_gains):
        self.game = Game(MOBILE_LANE_COUNT)
        self.dynamics = Dynamics(self.game)
        self.conditions = conditions
        source = json.loads(Path(__file__).with_name("checkpoint_precision.json").read_text())
        warm_weights = [source["parameters"][name] for name in PARAMETERS]
        self.policies = {"scripted": MobilePolicy(SCRIPT_WEIGHTS),
                         "warm": MobilePolicy(warm_weights).configure_flicks(source["motion"])}
        self.policies.update({name: load_policy(path) for name, path in zip(names, paths, strict=True)})
        if motion_matched_script:
            motion = json.loads(paths[0].read_text())["motion"]
            self.policies["script_matched"] = MobilePolicy(SCRIPT_WEIGHTS).configure_flicks(motion)
        for index, gain in enumerate(tangent_gains, 1):
            self.policies[f"tangent_{index}"] = TangentFeedback(load_policy(paths[0]), self.game, gain)

    def trial(self, case):
        condition, family, bpm, seed = case
        chart = GENERATORS[family](np.random.default_rng(seed), bpm)
        chart_hash = sha256(json.dumps([asdict(note) for note in chart.notes], separators=(",", ":")).encode()).hexdigest()
        self.dynamics.apply(self.conditions[condition])
        return {"case": list(case), "rows": [
            {"condition": condition, "family": family, "bpm": bpm, "seed": seed, "policy": name,
             "chart_sha256": chart_hash, **measure(self.game, chart, policy)} for name, policy in self.policies.items()
        ]}


worker_bench = None


def init_worker(paths, names, conditions, motion_matched_script, tangent_gains):
    global worker_bench
    worker_bench = Bench(paths, names, conditions, motion_matched_script, tangent_gains)


def trial_worker(case):
    return worker_bench.trial(case)


def evaluation_cases(path, conditions, generators, tempos, seed, per_tempo):
    if path is None:
        return [(condition, name, bpm, seed + family * 1_000_000 + 1000 * bpm + trial)
                for condition in conditions for family, name in enumerate(generators)
                for bpm in tempos for trial in range(per_tempo)]
    records = json.loads(path.read_text())
    if not isinstance(records, list) or not records:
        raise ValueError("Provide a nonempty list of evaluation cases.")
    cases = []
    for record in records:
        if not isinstance(record, list) or len(record) != 4:
            raise ValueError("Each case must list a condition, chart family, tempo, and seed.")
        condition, family, bpm, chart_seed = record
        if (not isinstance(condition, str) or condition not in conditions
                or not isinstance(family, str) or family not in GENERATORS or type(bpm) is not int
                or not 60 <= bpm <= 220 or type(chart_seed) is not int or chart_seed < 0):
            raise ValueError(f"Invalid evaluation case: {record}")
        cases.append(tuple(record))
    if len(set(cases)) != len(cases):
        raise ValueError("Report each evaluation case only once.")
    return cases


def run_bank(bench, paths, names, cases, args):
    conditions = bench.conditions
    sources = [Path(__file__).with_name(f"{name}.py") for name in (
        "mobile_evaluate", "mobile_charts", "mobile_control", "mobile_holdout", "charts", "play", "model",
        "judge", "evaluate", "dynamics", "train", "motion_search", "training_domain",
    )]
    sources.extend(Path(__file__).with_name("experiments") / f"{name}.py"
                   for name in ("parallel_feedback", "mechanics_bank", "tangent_feedback"))
    config = {"cases": [list(case) for case in cases], "conditions": {k: asdict(v) for k, v in conditions.items()},
              "motion_matched_script": args.motion_matched_script,
              "away_tangent_gains": args.away_tangent_gain,
              "checkpoint_sha256": [sha256(path.read_bytes()).hexdigest() for path in paths],
              "warm_sha256": sha256(Path(__file__).with_name("checkpoint_precision.json").read_bytes()).hexdigest(),
              "sources": {path.name: sha256(path.read_bytes()).hexdigest() for path in sources},
              "mujoco": mujoco.__version__, "numpy": np.__version__}
    with ExitStack() as stack:
        journal = None
        completed = {}
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            lock = stack.enter_context(args.output.with_suffix(".lock").open("w"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            manifest = args.output.with_suffix(".manifest.json")
            journal = stack.enter_context(args.output.with_suffix(".jsonl").open("a+b"))
            if manifest.exists():
                require(json.loads(manifest.read_text())["config"] == config,
                        "Resume with the original checkpoints, evaluator, and chart bank.")
                completed = {tuple(item["case"]): item for item in load_journal(journal)}
            else:
                snapshot = args.output.parent / "source"
                snapshot.mkdir(exist_ok=True)
                for path in sources:
                    (snapshot / path.name).write_bytes(path.read_bytes())
                save(manifest, {"config": config, "command": shlex.join([sys.executable, "-m", __spec__.name, *sys.argv[1:]])})
        pending = [case for case in cases if case not in completed]
        print(f"Saved {len(completed)}/{len(cases)} matched charts", flush=True)
        if args.workers > 1 and pending:
            workers = stack.enter_context(ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker,
                                                              initargs=(paths, names, conditions, args.motion_matched_script,
                                                                        args.away_tangent_gain)))
            results = workers.map(trial_worker, pending)
        else:
            results = map(bench.trial, pending)
        for item in results:
            if journal is not None:
                journal.write((json.dumps(item, allow_nan=False, separators=(",", ":")) + "\n").encode())
                journal.flush()
            completed[tuple(item["case"])] = item
            if len(completed) % 24 == 0:
                print(f"Saved {len(completed)}/{len(cases)} matched charts", flush=True)
    return [row for case in cases for row in completed[case]["rows"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, action="append")
    parser.add_argument("--per-tempo", type=int, default=6)
    parser.add_argument("--seed", type=int, default=TEST_SEED)
    parser.add_argument("--cases", type=Path, help="Replay an exact JSON list of condition, chart family, tempo, and seed")
    parser.add_argument("--tempos", type=int, nargs="+", default=TEST_TEMPOS, metavar="BPM",
                        help="Evaluation tempos, 100 145 185 by default")
    parser.add_argument("--perturb", action="store_true", help="Include a high-friction soft-wrist condition")
    parser.add_argument("--mechanics", type=Path, help="JSON object of additional named mechanics conditions")
    parser.add_argument("--sprint", action="store_true", help="Include fast alternating outer-tile charts")
    parser.add_argument("--wide", action="store_true", help="Include simultaneous outer-tile tap charts")
    parser.add_argument("--quartets", action="store_true", help="Include four-note chords")
    parser.add_argument("--span", action="store_true", help="Include holds with notes across the panel")
    parser.add_argument("--transfer", action="store_true", help="Include fast transfers before and after holds")
    parser.add_argument("--bridge", action="store_true", help="Include two outer flicks with short spacing and optional holds")
    parser.add_argument("--counterstep", action="store_true", help="Include repeated flick reversals with alternating hand positions")
    parser.add_argument("--motion-matched-script", action="store_true",
                        help="Run the scripted finger weights with the checkpoint's motion settings")
    parser.add_argument("--away-tangent-gain", type=float, action="append", default=[],
                        help="Test measured away travel feedback on the first checkpoint")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.per_tempo < 1 or args.seed < 0 or args.workers < 1:
        parser.error("Use at least one chart per tempo, a nonnegative seed, and at least one worker.")
    if len(set(args.tempos)) != len(args.tempos) or any(not 60 <= bpm <= 220 for bpm in args.tempos):
        parser.error("Choose distinct evaluation tempos from 60 to 220 BPM.")
    if any(not np.isfinite(gain) or gain <= 0. for gain in args.away_tangent_gain):
        parser.error("Away tangential feedback gains must be positive and finite.")
    paths = args.checkpoint or [MOBILE_CHECKPOINT]
    if len(paths) != 1 and args.motion_matched_script:
        parser.error("Compare scripted weights with one checkpoint at a time.")
    names = ["trained" if len(paths) == 1 else f"trained_{index + 1}" for index in range(len(paths))]
    conditions = {"nominal": Factors()}
    if args.perturb:
        conditions["grippy_soft"] = Factors(friction=1.25, wrist_stiffness=.8)
    if args.mechanics:
        try:
            custom = json.loads(args.mechanics.read_text())
            if not isinstance(custom, dict) or conditions.keys() & custom.keys():
                raise ValueError("Use unique names for additional mechanics conditions.")
            conditions.update({name: Factors(**values) for name, values in custom.items()})
        except (OSError, ValueError, TypeError) as error:
            parser.error(str(error))
    bench = Bench(paths, names, conditions, args.motion_matched_script, args.away_tangent_gain)
    policies = bench.policies
    controls = {}
    for name, path in zip(names, paths, strict=True):
        policy = policies[name]
        require(isinstance(policy, MobilePolicy), "Evaluate with a five-lane checkpoint.")
        launch = MOBILE_STAGES["sweep"]
        nominal = measure(bench.game, launch, policy)
        disabled = measure(bench.game, launch, policy, contact=False)
        parked = load_policy(path)
        parked.move = False
        stationary = measure(bench.game, launch, parked)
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
        if args.wide:
            wide = MOBILE_STAGES["spread"]
            controls[name]["wide_step"] = measure(bench.game, wide, policy)
            controls[name]["wide_step_contact_disabled"] = measure(bench.game, wide, policy, contact=False)
        if args.quartets:
            quartets = MOBILE_STAGES["quartets"]
            controls[name]["quartets"] = measure(bench.game, quartets, policy)
            controls[name]["quartets_contact_disabled"] = measure(bench.game, quartets, policy, contact=False)
        if args.span:
            span = MOBILE_STAGES["span"]
            controls[name]["held_reach"] = measure(bench.game, span, policy)
            controls[name]["held_reach_contact_disabled"] = measure(bench.game, span, policy, contact=False)
        if args.bridge:
            bridge = MOBILE_STAGES["bridge"]
            controls[name]["pulse_bridge"] = measure(bench.game, bridge, policy)
            controls[name]["pulse_bridge_contact_disabled"] = measure(bench.game, bridge, policy, contact=False)
        print(f"{name} Crossfade {nominal['hits']}/{nominal['notes']}, parked {stationary['hits']}/{stationary['notes']}, "
              f"contact disabled {disabled['hits']}/{disabled['notes']}, range {nominal['slide_range_mm']} mm", flush=True)

    generators = ["mobile_chart", "relay_chart"]
    if args.sprint:
        generators.append("sprint_chart")
    if args.wide:
        generators.append("wide_chart")
    if args.quartets:
        generators.append("quartet_chart")
    if args.span:
        generators.append("span_chart")
    if args.transfer:
        generators.append("transfer_chart")
    if args.bridge:
        generators.append("bridge_chart")
    if args.counterstep:
        generators.append("counterstep_chart")
    try:
        cases = evaluation_cases(args.cases, conditions, generators, args.tempos, args.seed, args.per_tempo)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    tested_conditions = dict.fromkeys(case[0] for case in cases)
    tested_families = dict.fromkeys(case[1] for case in cases)
    tested_tempos = dict.fromkeys(case[2] for case in cases)
    rows = run_bank(bench, paths, names, cases, args)
    report = {"seed_base": args.seed, "per_tempo": args.per_tempo, "controls": controls, "rows": rows,
              "conditions": {name: asdict(conditions[name]) for name in tested_conditions}}
    report["summary"] = {key: {policy: summarize([row for row in rows if row["condition"] == key and row["policy"] == policy])
                               for policy in policies} for key in tested_conditions}
    report["by_tempo"] = {key: {str(bpm): {policy: summarize([row for row in rows if row["condition"] == key
                                                              and row["policy"] == policy and row["bpm"] == bpm])
                                          for policy in policies} for bpm in tested_tempos} for key in tested_conditions}
    report["by_family"] = {
        condition: {
            family: {
                policy: summarize([row for row in rows if row["condition"] == condition
                                   and row["family"] == family and row["policy"] == policy])
                for policy in policies
            }
            for family in tested_families
        }
        for condition in tested_conditions
    }
    for condition, scores in report["summary"].items():
        for policy, entry in scores.items():
            print(f"{condition} {policy} {entry['hits']}/{entry['notes']} hits, "
                  f"{entry['extra_touches']} extra, {entry['broken_holds']} broken holds, {entry['timing_mae_ms']} ms MAE")
    if args.output:
        save(args.output, report)


if __name__ == "__main__":
    main()
