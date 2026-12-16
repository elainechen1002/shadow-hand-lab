"""Tabulate hold breaks against adjacent flick timings in a matched run."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from rhythm.play import Game
from rhythm.train import load_policy
from .stress_charts import stress_chart


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", default="saved")
    parser.add_argument("--profile", default="refined")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    policy = load_policy(config["checkpoints"][args.checkpoint]).configure_flicks(config["profiles"][args.profile])
    game = Game()
    rows = []
    for bpm, seeds in config["chart_seeds"].items():
        for seed in seeds:
            chart = stress_chart(np.random.default_rng(seed), int(bpm), config["chart_family"], config["phrases"])
            judge = game.run(chart, policy)
            for result in judge.results:
                if result.outcome != "broken_hold":
                    continue
                close = [n for n in chart.notes if n.kind == "flick" and -.010 <= result.time-n.time <= .24]
                nearest = min(close, key=lambda note: abs(result.time-note.time), default=None)
                rows.append({
                    "bpm": int(bpm), "seed": seed, "hold_lane": result.finger, "broken_s": result.time,
                    "nearest_flick": None if nearest is None else "away" if nearest.direction == -1 else "toward",
                    "lag_ms": None if nearest is None else round(1000 * (result.time - nearest.time), 3),
                })
    args.out.write_text(json.dumps(rows, indent=2) + "\n")
    counts = Counter(row["nearest_flick"] for row in rows)
    print("Hold breaks nearest each flick direction", dict(counts))
    for direction in ("away", "toward"):
        lags = [row["lag_ms"] for row in rows if row["nearest_flick"] == direction]
        if lags:
            print(direction, "10th/50th/90th percentile lag (ms)", np.percentile(lags, (10, 50, 90)))


if __name__ == "__main__":
    main()
