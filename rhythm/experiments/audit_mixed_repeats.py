"""Trace each missed trial in the matched mixed-training repeat confirmation."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from rhythm.flick_trace import trace_chart
from rhythm.play import Game
from rhythm.train import load_policy, save
from .stress_charts import stress_chart


def main():
    runs = Path(__file__).parent / "runs"
    report = json.loads((runs / "mixed-confirm-flick_repeats" / "report.json").read_text())
    out = runs / "mixed-repeat-audit" / "traces.json"
    old = json.loads(out.read_text()) if out.exists() else {}
    totals = Counter()
    game = Game()
    for row in report["rows"]:
        if not row["arms"]["mixed"]["failed_flicks"]:
            continue
        checkpoint = row["checkpoint"]
        bpm, seed = row["bpm"], row["seed"]
        case = f"{checkpoint}/{bpm}/{seed}"
        if case not in old:
            path = report["config"]["checkpoint_overrides"]["mixed"][checkpoint]
            rng = np.random.default_rng(seed)
            chart = stress_chart(rng, bpm, "flick_repeats", report["config"]["phrases"])
            score, traces = trace_chart(game, chart, load_policy(path))
            if score["hits"] != row["arms"]["mixed"]["hits"]:
                raise RuntimeError(f"Cannot reproduce {case}")
            old[case] = []
            for trace in traces:
                if trace["reason"] == "hit":
                    continue
                index = trace["result"]["index"]
                preceding = [note for note in chart.notes[:index] if note.lane == trace["note"]["lane"]]
                trace["phrase_slot"] = index % 5
                if preceding:
                    trace["prior_same_lane_interval_ms"] = 1000 * (trace["note"]["time"] - preceding[-1].time)
                old[case].append(trace)
            save(out, old)
        for trace in old[case]:
            totals[bpm, trace["phrase_slot"], trace["reason"]] += 1
    for key, count in sorted(totals.items()):
        print(*key, count)


if __name__ == "__main__":
    main()
