"""Matched non-training tests under fingertip friction and wrist perturbations."""

import argparse
import json
from pathlib import Path

import numpy as np

from rhythm.charts import STAGES, TEST_TEMPOS, generated_chart
from rhythm.model import WRIST_JOINT
from rhythm.play import Game
from rhythm.train import CHECKPOINT, load_policy, save
from .paired import collect, summary
from .stress_charts import STRESS_FAMILIES, stress_chart


VARIANTS = {
    "nominal": (1., 1.),
    "lower_friction": (.75, 1.),
    "higher_friction": (1.25, 1.),
    "softer_wrist": (1., .8),
    "firmer_wrist": (1., 1.25),
    "slick_and_soft": (.75, .8),
    "grippy_and_firm": (1.25, 1.25),
}


def panel_friction(game, policy):
    game.reset(STAGES["signature"])
    while not game.done:
        game.step(policy)
        for contact in game.data.contact:
            a, b = contact.geom
            if (a == game.panel and b in game.tips or b == game.panel and a in game.tips) and contact.efc_address >= 0:
                return list(contact.friction[:2])
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    game = Game()
    policies = {"baseline": load_policy(CHECKPOINT), "coordinated": load_policy(args.checkpoint)}
    wrist = game.model.joint(WRIST_JOINT)
    dof = int(wrist.dofadr[0])
    qpos = int(wrist.qposadr[0])
    stiffness = float(wrist.stiffness[0])
    damping = float(game.model.dof_damping[dof])
    rest = float(game.model.qpos_spring[qpos])
    geoms = [game.panel, *sorted(game.tips)]
    friction = game.model.geom_friction[geoms, 0].copy()
    cases = []
    for family_index, family in enumerate(("standard", *STRESS_FAMILIES)):
        for bpm in TEST_TEMPOS:
            for trial in range(3):
                seed = 3900000 + family_index*100000 + bpm*100 + trial
                rng = np.random.default_rng(seed)
                chart = (generated_chart(rng, bpm, phrases=5) if family == "standard"
                         else stress_chart(rng, bpm, family, 4))
                cases.append((family, bpm, seed, chart))
    config = {
        "variants": {name: list(values) for name, values in VARIANTS.items()},
        "checkpoint": str(args.checkpoint), "seeds": [[family,bpm,seed] for family,bpm,seed,_ in cases],
    }
    report = json.loads(args.out.read_text()) if args.out.exists() else {"config": config, "runs": {}}
    if report["config"] != config:
        raise ValueError("Resume requires identical conditions and checkpoint.")
    for name, (f, s) in VARIANTS.items():
        if name in report["runs"]:
            continue
        game.model.geom_friction[geoms, 0] = friction * f
        wrist.stiffness[0] = stiffness * s
        game.model.dof_damping[dof] = damping * np.sqrt(s)
        game.model.qpos_spring[qpos] = rest / s
        effective = panel_friction(game, policies["baseline"])
        signatures = {label: game.run(STAGES["signature"], policy).score.record() for label, policy in policies.items()}
        rows = [
            {"family": family, "bpm": bpm, "seed": seed,
             "arms": {label: collect(game, chart, policy) for label, policy in policies.items()}}
            for family,bpm,seed,chart in cases
        ]
        report["runs"][name] = {
            "effective_loaded_sliding_friction": effective,
            "signature": signatures,
            "summary": summary(rows),
            "families": {family: summary([row for row in rows if row["family"] == family])
                         for family in ("standard", *STRESS_FAMILIES)},
            "rows": rows,
        }
        save(args.out, report)
        print(name, "mu", effective, {
            label: (score["hits"], score["notes"], score["extra_touches"], score["broken_holds"])
            for label, score in report["runs"][name]["summary"].items()
        }, flush=True)


if __name__ == "__main__":
    main()
