"""Benchmark adaptive pouring and repeat the trials with mug feedback removed."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from math import sqrt
from pathlib import Path

import numpy as np

from .feedback import FEEDBACK_POLICY, PAIRED_FLOWS, Meter, TARGETS, paired_conditions, rollout
from .model import MUG_CAPACITY
from .scenarios import FACTORS, factor_cases, random_case
from .task import CONTROL_DT, Conditions, PourTask, start_at


HERE = Path(__file__).resolve().parent


def summarize(results):
    total = len(results)
    success = sum(result.success for result, _ in results)
    errors = [abs(result.cup - result.target) for result, _ in results]
    return {
        "trials": total,
        "successes": success,
        "success_rate": success / total,
        "mean_error_pp": float(np.mean(errors) * 100 / MUG_CAPACITY),
        "spilled_parcels": sum(result.spilled for result, _ in results),
        "trials_with_spills": sum(bool(result.spilled) for result, _ in results),
        "missed_pickups": sum(not result.picked_up for result, _ in results),
        "drops": sum(result.dropped for result, _ in results),
        "unstable": sum(result.unstable for result, _ in results),
        "mean_seconds": float(np.mean([seconds for _, seconds in results])),
    }


def metric_rows(task, motion, meter, cases, mode="feedback"):
    nominal_weights = {}
    if mode == "replay":
        for target in TARGETS:
            trace = []
            nominal = Conditions(target=target, initial_water=45, sensor_delay=2)
            rollout(task, motion, meter, start_at(1, 1), nominal, trace=trace)
            nominal_weights[target] = [row[1:3] for row in trace]

    rows = []
    for start, conditions in cases:
        if mode == "legacy":
            outcome = task.run(motion, start, conditions=conditions)
        else:
            replay = nominal_weights.get(conditions.target)
            outcome = rollout(task, motion, meter, start, conditions, replay=replay)
        rows.append((outcome, task.steps * CONTROL_DT))
    return rows


def evaluate_seed(record, motion, cases):
    task = PourTask()
    meter = Meter(**record["meter"])
    feedback = metric_rows(task, motion, meter, cases)
    replay = metric_rows(task, motion, meter, cases, mode="replay")
    by_target = {}
    for target in TARGETS:
        matching = [row for row in feedback if row[0].target == target]
        by_target[str(round(target / MUG_CAPACITY * 100))] = summarize(matching)

    entry = {"seed": record["seed"], "feedback": summarize(feedback), "replayed_scale": summarize(replay),
             "by_target_percent": by_target}
    print(f"Seed {record['seed']} · feedback {entry['feedback']['successes']}/{len(cases)}"
          f" · nominal sensor replay {entry['replayed_scale']['successes']}/{len(cases)}", flush=True)
    return entry


def evaluate_reference(motion, legacy_motion, meter, cases):
    task = PourTask()
    legacy = summarize(metric_rows(task, legacy_motion, meter, cases, mode="legacy"))
    sweep = {factor: summarize(metric_rows(task, motion, meter, list(factor_cases(factor))))
             for factor in FACTORS}
    return legacy, sweep


def paired_trace(task, motion, meter, path):
    # Identical starts and load-cell noise. Only the mid-pour flow change differs.
    start = start_at(1, 1)
    outcomes = {}
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("case", "time_s", "scale_parcels", "scale_rate", "cup_parcels",
                         "wrist_rad", "command_rad", "phase", "flow_multiplier", "mug_capacity", "target"))
        for label, flow in PAIRED_FLOWS.items():
            conditions = paired_conditions(flow)
            trace = []
            result = rollout(task, motion, meter, start, conditions, trace=trace)
            for row in trace:
                writer.writerow((label, *row, conditions.flow_before if row[0] < conditions.switch_time else flow,
                                 MUG_CAPACITY, conditions.target))
            cutoffs = [row[0] for i, row in enumerate(trace)
                       if row[6] == "weigh" and (i == 0 or trace[i - 1][6] != "weigh")]
            outcomes[label] = {"fill_percent": result.cup * 100 / MUG_CAPACITY, "spilled": result.spilled,
                               "returns_s": cutoffs, "success": result.success}
    return outcomes


def wilson(summary):
    n, p, z = summary["trials"], summary["success_rate"], 1.96
    scale = 1 + z * z / n
    midpoint = (p + z * z / (2 * n)) / scale
    width = z * sqrt(p * (1 - p) / n + (z / (2 * n))**2) / scale
    return [max(0., midpoint - width), min(1., midpoint + width)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, default=FEEDBACK_POLICY)
    parser.add_argument("--episodes", type=int, default=60)
    parser.add_argument("--seed", type=int, default=44117)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", type=Path, default=HERE / "feedback_results.json")
    parser.add_argument("--trace", type=Path, default=HERE / "feedback_trace.csv")
    args = parser.parse_args()
    if args.episodes < 3 or args.episodes % 3 or args.workers < 1:
        parser.error("Use positive workers and at least three episodes in a multiple of three.")

    record = json.loads(args.policy.read_text())
    rng = np.random.default_rng(args.seed)
    cases = [random_case(rng, i, held_out=True) for i in range(args.episodes)]
    chosen = next(policy for policy in record["policies"] if policy["seed"] == record["selected_seed"])
    motion = record["motion"]
    meter = Meter(**chosen["meter"])

    with ProcessPoolExecutor(max_workers=min(args.workers, len(record["policies"]) + 1)) as executor:
        jobs = [executor.submit(evaluate_seed, policy, motion, cases) for policy in record["policies"]]
        comparison = executor.submit(evaluate_reference, motion, record.get("legacy_motion", motion), meter, cases)
        seeds = [job.result() for job in jobs]
        legacy, sweep = comparison.result()
    selected = next(seed for seed in seeds if seed["seed"] == chosen["seed"])
    rates = [seed["feedback"]["success_rate"] for seed in seeds]
    result = {
        "evaluation_seed": args.seed,
        "selected_seed": chosen["seed"],
        "seeds": seeds,
        "mean_success_rate": float(np.mean(rates)),
        "seed_std": float(np.std(rates, ddof=1)) if len(rates) > 1 else 0.,
        "selected_wilson_95": wilson(selected["feedback"]),
        "legacy": legacy,
        "factor_sweep": sweep,
        "paired_flow": paired_trace(PourTask(), motion, meter, args.trace),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Across seeds {result['mean_success_rate']:.1%} ± {result['seed_std']:.1%} (sample SD)")
    print(f"Selected seed {chosen['seed']} · {selected['feedback']['success_rate']:.1%} adaptive"
          f" · {selected['replayed_scale']['success_rate']:.1%} replay"
          f" · {legacy['success_rate']:.1%} previous policy")
    print(f"Saved {args.output} and {args.trace}")
    meets_target = selected["feedback"]["success_rate"] >= .95
    print("PASS" if meets_target else "FAIL · selected policy fell below 95%")
    return 0 if meets_target else 1


if __name__ == "__main__":
    raise SystemExit(main())
