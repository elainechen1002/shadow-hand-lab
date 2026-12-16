"""Evaluate fixed motion variants on matched charts, with chart-level resume."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import shlex
import sys

import mujoco
import numpy as np

from rhythm.charts import STAGES, generated_chart
from rhythm.evaluate import flick_failure, physical_checks, success
from rhythm.play import Game
from rhythm.train import load_policy
from .stress_charts import STRESS_FAMILIES, stress_chart


def save(path, record):
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    partial.replace(path)


def collect(game, chart, policy):
    judge = game.run(chart, policy)
    score = judge.score
    failures = Counter()
    for outcome in judge.results:
        if outcome.outcome == "hit":
            continue
        note = chart.notes[outcome.index]
        if note.kind == "flick":
            failures[flick_failure(note, outcome)] += 1
        else:
            failures[f"{note.kind}/{outcome.outcome}"] += 1
    return {
        **score.record(), "notes": len(chart.notes),
        "abs_timing_error_sum_ms": sum(abs(value) for value in score.errors_ms),
        "hit_errors_ms": {str(result.index): round(result.timing_ms, 5) for result in judge.results
                          if result.outcome == "hit"},
        "wrist_pitch_deg": np.round(np.rad2deg((game.wrist_min, game.wrist_max)), 5).tolist(),
        "mujoco_warnings": {mujoco.mjtWarning(index).name: int(count)
                            for index, count in enumerate(game.data.warning.number) if count},
        "failures": dict(failures),
    }


game = None
policies = None


def init_worker(paths, profiles):
    global game, policies
    game = Game()
    policies = {
        name: {arm: load_policy(arm_paths[arm]).configure_flicks(profile) for arm, profile in profiles.items()}
        for name, arm_paths in paths.items()
    }


def job(checkpoint, bpm, seed, phrases, family):
    rng = np.random.default_rng(seed)
    chart = (generated_chart(rng, bpm, phrases=phrases) if family == "standard"
             else stress_chart(rng, bpm, family, phrases))
    return {
        "checkpoint": checkpoint, "bpm": bpm, "seed": seed,
        "arms": {name: collect(game, chart, policy) for name, policy in policies[checkpoint].items()},
    }


def summary(rows):
    if not rows:
        return {}
    results = {}
    for arm in rows[0]["arms"]:
        items = [row["arms"][arm] for row in rows]
        totals = {key: sum(i[key] for i in items)
                  for key in ("notes", "hits", "misses", "extra_touches", "broken_holds", "failed_flicks")}
        totals["timing_mae_ms"] = round(sum(i["abs_timing_error_sum_ms"] for i in items) /
                                        max(1, totals["hits"]), 4)
        failures = Counter()
        warnings = Counter()
        for item in items:
            failures.update(item["failures"])
            warnings.update(item.get("mujoco_warnings", {}))
        totals["failures"] = dict(sorted(failures.items()))
        totals["mujoco_warnings"] = dict(sorted(warnings.items()))
        deltas = [row["arms"][arm]["hits"] - row["arms"]["baseline"]["hits"] for row in rows]
        totals["paired_chart_wins"] = sum(d > 0 for d in deltas)
        totals["paired_chart_losses"] = sum(d < 0 for d in deltas)
        timing_deltas = []
        for row in rows:
            base_times = row["arms"]["baseline"]["hit_errors_ms"]
            times = row["arms"][arm]["hit_errors_ms"]
            timing_deltas.extend(abs(times[index]) - abs(value) for index, value in base_times.items()
                                 if index in times)
        totals["common_hits"] = len(timing_deltas)
        totals["common_hit_timing_mae_delta_ms"] = round(float(np.mean(timing_deltas)), 4) if timing_deltas else None
        results[arm] = totals
    return results


def paired_intervals(rows, bootstrap_seed):
    """Resample charts within tempo, keeping each chart's checkpoints paired."""
    sampled = defaultdict(list)
    for row in rows:
        sampled[row["bpm"], row["seed"]].append(row["arms"])
    groups = defaultdict(list)
    arms = tuple(rows[0]["arms"])
    for (bpm, _), pairs in sorted(sampled.items()):
        groups[bpm].append([sum(leg["baseline"]["notes"] for leg in pairs), *(
            sum(leg[name]["hits"] - leg["baseline"]["hits"] for leg in pairs) for name in arms
        )])
    rng = np.random.default_rng(bootstrap_seed)
    contributions = []
    for cases in groups.values():
        values = np.asarray(cases)
        picks = rng.integers(len(values), size=(4000, len(values)))
        contributions.append(values[picks].sum(axis=1))
    totals = np.sum(contributions, axis=0)
    return {name: np.round(np.percentile(100 * totals[:, i+1] / totals[:, 0], (2.5, 97.5)), 3).tolist()
            for i, name in enumerate(arms)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive.")
    config = json.loads(args.config.read_text())
    family = config.get("chart_family", "standard")
    if family not in ("standard", *STRESS_FAMILIES):
        raise ValueError(f"Unknown chart family: {family}")
    checkpoints, profiles = config["checkpoints"], config["profiles"]
    if profiles.get("baseline") != {}:
        raise ValueError("The baseline profile must use unmodified checkpoint parameters.")
    overrides = config.get("checkpoint_overrides", {})
    if overrides.keys() - (profiles.keys() - {"baseline"}) or any(set(paths) != set(checkpoints)
                                                                  for paths in overrides.values()):
        raise ValueError("Overrides must name a candidate and supply a path per training seed.")
    paths = {
        name: {arm: overrides[arm][name] if arm in overrides else path for arm in profiles}
        for name, path in checkpoints.items()
    }
    key = lambda row: (row["checkpoint"], row["bpm"], row["seed"])
    provenance = {
        "mujoco": mujoco.__version__, "numpy": np.__version__,
        "checkpoint_sha256": {name: {arm: sha256(Path(path).read_bytes()).hexdigest()
                                     for arm, path in arm_paths.items()} for name, arm_paths in paths.items()},
        "source_sha256": {path.name: sha256(path.read_bytes()).hexdigest() for path in (
            Path(__file__), Path(__file__).with_name("stress_charts.py"), Path(__file__).with_name("parallel_feedback.py"),
            *(Path(__file__).parents[1] / f"{name}.py" for name in ("charts", "judge", "model", "play", "train", "evaluate"))
        )},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    report_path = args.out / "report.json"
    with (args.out / "run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if report_path.exists():
            report = json.loads(report_path.read_text())
            if report["config"] != config or report["provenance"] != provenance:
                raise ValueError("Resume with identical sources, checkpoints, and config.")
        else:
            command = shlex.join([sys.executable, "-m", __spec__.name, *sys.argv[1:]])
            report = {"config": config, "command": command, "provenance": provenance, "controls": {}, "rows": []}
            source = args.out / "source"
            source.mkdir(exist_ok=True)
            for name in provenance["source_sha256"]:
                directory = (Path(__file__).parent if name in ("paired.py", "stress_charts.py", "parallel_feedback.py")
                             else Path(__file__).parents[1])
                original = directory / name
                (source / name).write_bytes(original.read_bytes())
            local_game = Game()
            physical_checks(local_game)
            for name, arm_paths in paths.items():
                for arm, profile in profiles.items():
                    policy = load_policy(arm_paths[arm]).configure_flicks(profile)
                    sig = local_game.run(STAGES["signature"], policy)
                    sig_score = sig.score.record()
                    valid = success(sig, 4)
                    no_contact = local_game.run(STAGES["signature"], policy, contact=False)
                    if not valid or no_contact.score.hits or no_contact.touches:
                        raise RuntimeError(f"Contact or signature check failed for {name}, {arm}.")
                    report["controls"][f"{name}/{arm}"] = {
                        "signature": sig_score, "contact_disabled": no_contact.score.record(),
                        "signature_touches": [asdict(event) for event in sig.touches],
                    }
            save(report_path, report)
        done = {key(row) for row in report["rows"]}
        cases = [(seed_name, int(bpm), seed, config["phrases"], family) for seed_name in checkpoints
                 for bpm, seeds in config["chart_seeds"].items() for seed in seeds]
        jobs = [item for item in cases if item[:3] not in done]
        print(f"Saved {len(done)}/{len(cases)} matched trials", flush=True)
        if jobs:
            with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker,
                                     initargs=(paths, profiles)) as workers:
                for future in as_completed([workers.submit(job, *item) for item in jobs]):
                    report["rows"].append(future.result())
                    save(report_path, report)
                    if len(report["rows"]) % 24 == 0:
                        print(f"Saved {len(report['rows'])}/{len(cases)} matched trials", flush=True)
        rows = sorted(report["rows"], key=key)
        report["summary"] = summary(rows)
        report["by_checkpoint"] = {name: summary([row for row in rows if row["checkpoint"] == name])
                                   for name in checkpoints}
        report["by_tempo"] = {bpm: summary([row for row in rows if row["bpm"] == int(bpm)])
                              for bpm in config["chart_seeds"]}
        report["paired_gain_ci_percentage_points"] = paired_intervals(rows, config["bootstrap_seed"])
        report["rows"] = rows
        save(report_path, report)
        print(json.dumps(report["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
