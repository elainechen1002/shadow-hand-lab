"""Probe shared-wrist coupling without changing the baseline controller or judge."""

from collections import Counter
import json
from pathlib import Path

import numpy as np

from rhythm.model import WRIST_JOINT
from rhythm.play import Game
from rhythm.train import CHECKPOINT, load_policy
from .paired import collect
from .stress_charts import stress_chart


HERE = Path(__file__).parent
SCALES = (.5, 1., 2.5, 6.)
FAMILIES = ("opposed_flicks", "hold_with_flicks")
MOTION = {"toward_min_s": .07, "away_start_tendon_rad": 1.16}


def main():
    out = HERE / "wrist_coupling.json"
    report = {"scales": SCALES, "motion": MOTION, "cases": {}, "arms": {}}
    game = Game()
    model = game.model
    wrist = model.joint(WRIST_JOINT).id
    dof = model.jnt_dofadr[wrist]
    qpos = model.jnt_qposadr[wrist]
    stiffness = model.jnt_stiffness[wrist]
    damping = model.dof_damping[dof]
    spring_position = model.qpos_spring[qpos]
    policy = load_policy(CHECKPOINT).configure_flicks(MOTION)
    for family in FAMILIES:
        config = json.loads((HERE / f"flick_confirmation_{family}.json").read_text())
        report["cases"][family] = config["chart_seeds"]
        for scale in SCALES:
            model.jnt_stiffness[wrist] = stiffness * scale
            model.dof_damping[dof] = damping * np.sqrt(scale)
            model.qpos_spring[qpos] = spring_position / scale
            rows = []
            for bpm, seeds in config["chart_seeds"].items():
                for seed in seeds:
                    chart = stress_chart(np.random.default_rng(seed), int(bpm), family, config["phrases"])
                    rows.append({"bpm": int(bpm), "seed": seed, **collect(game, chart, policy)})
            failures = Counter()
            for item in rows:
                failures.update(item["failures"])
            record = {
                "hits": sum(row["hits"] for row in rows), "notes": sum(row["notes"] for row in rows),
                "extra_touches": sum(row["extra_touches"] for row in rows),
                "broken_holds": sum(row["broken_holds"] for row in rows),
                "failure_types": dict(failures),
                "min_wrist_pitch_deg": min(row["wrist_pitch_deg"][0] for row in rows),
                "rows": rows,
            }
            report["arms"][f"{family}/{scale:g}"] = record
            partial = out.with_suffix(".partial")
            partial.write_text(json.dumps(report, separators=(",", ":")) + "\n")
            partial.replace(out)
            print(family, scale, {k: v for k, v in record.items() if k != "rows"}, flush=True)


if __name__ == "__main__":
    main()
