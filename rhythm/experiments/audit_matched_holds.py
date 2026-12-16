"""Replay both arms when a paired chart has a broken hold."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from rhythm.charts import generated_chart
from rhythm.flick_trace import trace_chart
from rhythm.play import Game
from rhythm.train import load_policy, save
from .stress_charts import stress_chart


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, action="append", required=True)
    parser.add_argument("--arms", nargs=2, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    provenance = {str(path): sha256(path.read_bytes()).hexdigest() for path in args.report}
    config = {"reports": provenance, "arms": args.arms}
    record = json.loads(args.out.read_text()) if args.out.exists() else {"config": config, "cases": {}}
    if record["config"] != config:
        raise ValueError("Resume requires the original matched reports and arms.")
    game = Game()
    for path in args.report:
        report = json.loads(path.read_text())
        settings = report["config"]
        family = settings.get("chart_family", "standard")
        for row in report["rows"]:
            if not any(row["arms"][arm]["broken_holds"] for arm in args.arms):
                continue
            checkpoint, bpm, seed = row["checkpoint"], row["bpm"], row["seed"]
            key = f"{family}/{checkpoint}/{bpm}/{seed}"
            if key in record["cases"]:
                continue
            rng = np.random.default_rng(seed)
            chart = (generated_chart(rng, bpm, phrases=settings["phrases"]) if family == "standard"
                     else stress_chart(rng, bpm, family, settings["phrases"]))
            traces = {}
            for arm in args.arms:
                overrides = settings.get("checkpoint_overrides", {}).get(arm, {})
                policy = load_policy(overrides.get(checkpoint, settings["checkpoints"][checkpoint]))
                policy.configure_flicks(settings["profiles"][arm])
                holds = []
                score, _ = trace_chart(game, chart, policy, holds)
                if any(score[field] != row["arms"][arm][field] for field in ("hits", "broken_holds")):
                    raise RuntimeError(f"Could not reproduce {key}/{arm}")
                for hold in holds:
                    if hold["result"]["outcome"] != "broken_hold":
                        continue
                    time = hold["result"]["time"]
                    hold["nearby_other_notes"] = [asdict(note) for note in chart.notes
                                                  if note.lane != hold["note"]["lane"]
                                                  and abs(time - note.time) < .16]
                    print(key, arm, hold["note"]["lane"], "at", round(time, 3), flush=True)
                traces[arm] = {"score": score, "holds": holds}
            record["cases"][key] = traces
            save(args.out, record)


if __name__ == "__main__":
    main()
