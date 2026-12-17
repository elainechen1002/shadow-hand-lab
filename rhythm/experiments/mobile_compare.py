"""Compare policies on matched five-lane chart seeds."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from ..train import save


COUNTS = ("hits", "notes", "extra_touches", "broken_holds", "failed_flicks", "outer_flick_pairs_hit")


def trials(report, policy):
    rows = [row for row in report["rows"] if row["policy"] == policy]
    index = {(row["condition"], row["family"], row["bpm"], row["seed"]): row for row in rows}
    if not index or len(index) != len(rows):
        raise ValueError(f"Expected one row per chart and condition for policy {policy!r}.")
    return index


def totals(rows):
    score = {field: sum(row.get(field, 0) for row in rows) for field in COUNTS}
    error = sum(row["abs_timing_error_sum_ms"] for row in rows)
    score["timing_mae_ms"] = error / score["hits"] if score["hits"] else None
    return score


def compare(reference, candidate, bootstrap_seed, samples):
    if reference.keys() != candidate.keys():
        raise ValueError("The policies must use the same chart seeds and conditions.")
    chart_blocks = defaultdict(lambda: [0, 0])
    by_condition = defaultdict(list)
    for key, previous in reference.items():
        current = candidate[key]
        signatures = (previous.get("chart_sha256"), current.get("chart_sha256"))
        if (previous["notes"] != current["notes"] or previous["tile_notes"] != current["tile_notes"]
                or (None not in signatures and signatures[0] != signatures[1])):
            raise ValueError(f"The two policies received different notes for {key}.")
        condition, *chart = key
        block = chart_blocks[tuple(chart)]
        block[0] += current["hits"] - previous["hits"]
        block[1] += previous["notes"]
        by_condition[condition].append((previous, current))

    # Repeated mechanics trials on the same chart seed remain in the same draw.
    blocks = np.asarray(list(chart_blocks.values()), dtype=np.int64)
    indices = np.random.default_rng(bootstrap_seed).integers(len(blocks), size=(samples, len(blocks)))
    draws = blocks[indices].sum(axis=1)
    interval = np.percentile(100. * draws[:, 0] / draws[:, 1], [2.5, 97.5])
    before = totals(list(reference.values()))
    after = totals(list(candidate.values()))
    return {
        "matched_charts": len(chart_blocks),
        "matched_trials": len(reference),
        "reference": before,
        "candidate": after,
        "hit_delta": after["hits"] - before["hits"],
        "hit_rate_delta_percentage_points": 100. * (after["hits"] - before["hits"]) / before["notes"],
        "chart_bootstrap_interval_95_percentage_points": interval.tolist(),
        "by_condition": {
            key: {"reference": totals([previous for previous, _ in pairs]),
                  "candidate": totals([current for _, current in pairs])}
            for key, pairs in by_condition.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--reference-report", type=Path)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--candidate", required=True, action="append")
    parser.add_argument("--bootstrap-seed", type=int, default=32129)
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.bootstrap_seed < 0 or args.samples < 1:
        parser.error("Provide a nonnegative bootstrap seed and at least one draw.")
    try:
        report = json.loads(args.report.read_text())
        source = json.loads(args.reference_report.read_text()) if args.reference_report else report
        if "conditions" in source and "conditions" in report and source["conditions"] != report["conditions"]:
            raise ValueError("The two reports use different physics conditions.")
        reference = trials(source, args.reference)
        comparisons = {name: compare(reference, trials(report, name), args.bootstrap_seed, args.samples)
                       for name in args.candidate}
    except (OSError, ValueError) as error:
        parser.error(str(error))
    result = {"report": str(args.report), "reference_report": str(args.reference_report or args.report),
              "reference": args.reference, "bootstrap_seed": args.bootstrap_seed, "samples": args.samples,
              "comparisons": comparisons}
    if args.output:
        save(args.output, result)
    for name, measurement in comparisons.items():
        low, high = measurement["chart_bootstrap_interval_95_percentage_points"]
        print(f"{name} {measurement['hit_delta']:+d} hits on {measurement['matched_charts']} charts "
              f"({measurement['hit_rate_delta_percentage_points']:+.3f} percentage points, "
              f"95% chart bootstrap {low:+.3f} to {high:+.3f})")


if __name__ == "__main__":
    main()
