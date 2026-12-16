"""Measure one motion change at a time on the saved evaluation charts."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from rhythm import play
from rhythm.charts import STAGES, TEST_SEED, TEST_TEMPOS, held_out_charts
from rhythm.train import CHECKPOINT, load_policy


OUTPUT = Path(__file__).with_name("paired_flick_probe.json")
SWEEP = {
    "away_prep_tendon": [1.59, 1.65, 1.77, 1.83],
    "away_end_tendon": [.15, .23, .45, .53],
    "away_sweep": [.028, .040, .063],
    "toward_sweep": [.028, .036, .062, .070, .082],
    "toward_lead": [.014, .025, .029],
}
AWAY_START_SWEEP = {
    "away_start_tendon": [1.25, 1.32, 1.46, 1.52, 1.6],
    "away_start_proximal": [.38, .40, .455, .48, .53],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--away-start", action="store_true")
    args = parser.parse_args()
    sweep = AWAY_START_SWEEP if args.away_start else SWEEP
    path = OUTPUT.with_name("away_start_probe.json") if args.away_start else OUTPUT
    game, charts = play.Game(), held_out_charts(4)
    seeds = [TEST_SEED + bpm * 1000 + i for bpm in TEST_TEMPOS for i in range(4)]
    digest = sha256(CHECKPOINT.read_bytes()).hexdigest()
    config = {"checkpoint_sha256": digest, "chart_seeds": seeds, "sweep": sweep}
    output = json.loads(path.read_text()) if path.exists() else {**config, "arms": {}}
    if any(output[key] != value for key, value in config.items()):
        raise RuntimeError("Probe configuration changed. Preserve the completed run first.")
    for name, value in [("checkpoint", None)] + [(name, value) for name, values in sweep.items() for value in values]:
        key = f"{name}={value}" if value is not None else name
        if key in output["arms"]:
            continue
        policy = load_policy(CHECKPOINT)
        prep, end = play.PREP.copy(), play.AWAY_END.copy()
        try:
            if name == "away_prep_tendon":
                play.PREP[2] = value
            elif name == "away_end_tendon":
                play.AWAY_END[2] = value
            elif name.startswith("away_start_"):
                policy.away_start = play.CURL.copy()
                policy.away_start[1 if name == "away_start_proximal" else 2] = value
            elif value is not None:
                setattr(policy, name, value)
            signature = game.run(STAGES["signature"], policy).score.record()
            scores = []
            for seed, chart in zip(seeds, charts):
                judge = game.run(chart, policy)
                failures = Counter("toward" if chart.notes[r.index].direction == 1 else "away"
                                   for r in judge.results if r.outcome != "hit" and chart.notes[r.index].kind == "flick")
                scores.append({"seed": seed, "bpm": chart.bpm, **judge.score.record(), "flicks": dict(failures)})
            output["arms"][key] = {"signature": signature, "scores": scores}
            partial = path.with_suffix(".partial")
            partial.write_text(json.dumps(output, indent=2) + "\n")
            partial.replace(path)
            print(key, sum(row["hits"] for row in scores),
                  {d: sum(row["flicks"].get(d, 0) for row in scores) for d in ("toward", "away")}, flush=True)
        finally:
            play.PREP[:] = prep
            play.AWAY_END[:] = end


if __name__ == "__main__":
    main()
