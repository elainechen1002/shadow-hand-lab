"""Probe whether measured normal-load relief helps high-friction away flicks."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import mujoco
import numpy as np

from rhythm.charts import generated_chart
from rhythm.judge import HIT_WINDOW
from rhythm.play import Game
from rhythm.train import load_policy, save
from .paired import collect
from .stress_charts import stress_chart
from .tangent_feedback import progress_deficit


HERE = Path(__file__).parent
POLICY = HERE.parents[0] / "checkpoint_coordination.json"
GRAINS = (0., .0015, .003, .0045)


class LoadRelief:
    def __init__(self, policy, game, gain, progress_slack=None):
        self.policy, self.game, self.gain = policy, game, gain
        self.progress_slack = progress_slack
        self.loads = np.zeros(4)
        self.scratch = np.zeros(6)

    def action(self, observation):
        command = self.policy.action(observation).reshape(4, 3)
        if not self.gain:
            return command.ravel()
        if observation.time == 0.:
            self.loads.fill(0.)
        loads = np.zeros(4)
        for index, contact in enumerate(self.game.data.contact):
            a, b = contact.geom
            if b == self.game.panel:
                a, b = b, a
            if a == self.game.panel and b in self.game.tips and contact.efc_address >= 0:
                mujoco.mj_contactForce(self.game.model, self.game.data, index, self.scratch)
                loads[self.game.tips[b]] += self.scratch[0]
        self.loads = .5 * self.loads + .5 * loads
        for lane, notes in enumerate(observation.preview):
            if observation.contacts[lane] != lane or command[lane, 1] < .30:
                continue
            onset = observation.contact_start[lane]
            if not .020 <= observation.time - onset <= .120:
                continue
            if any(note.kind == "flick" and note.direction == -1 and abs(onset - note.time) <= HIT_WINDOW
                   for note in notes):
                relief = min(.080, self.gain * max(0., self.loads[lane] - 18.))
                if self.progress_slack is not None:
                    progress = observation.contact_start_y[lane] - observation.contact_y_bounds[lane, 0]
                    deficit = progress_deficit(observation.time - onset, progress, self.progress_slack)
                    relief *= min(1., deficit / .0012)
                command[lane, 1] -= relief
        return command.ravel()


def main():
    out = HERE / "runs" / "away-load-relief" / "report.json"
    physics = json.loads((HERE / "runs" / "physics-robustness" / "results.json").read_text())
    settings = {"gains": list(GRAINS), "seeds": physics["config"]["seeds"],
                "checkpoint_sha256": sha256(POLICY.read_bytes()).hexdigest(),
                "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}
    report = json.loads(out.read_text()) if out.exists() else {"settings": settings, "arms": {}}
    if report["settings"] != settings:
        raise ValueError("Resume requires the same settings.")
    game = Game()
    geoms = [game.panel, *sorted(game.tips)]
    friction = game.model.geom_friction[geoms, 0].copy()
    charts = []
    for family, bpm, seed in settings["seeds"]:
        rng = np.random.default_rng(seed)
        chart = (generated_chart(rng, bpm, phrases=5) if family == "standard"
                 else stress_chart(rng, bpm, family, 4))
        charts.append((family, bpm, seed, chart))
    for factor in (1., 1.25):
        game.model.geom_friction[geoms, 0] = friction * factor
        for gain in GRAINS:
            label = f"{factor:g}/{gain:g}"
            if label in report["arms"]:
                continue
            rows = []
            counts = defaultdict(lambda: [0, 0, 0, 0])
            for family, bpm, seed, chart in charts:
                result = collect(game, chart, LoadRelief(load_policy(POLICY), game, gain))
                rows.append({"family": family, "bpm": bpm, "seed": seed, **result})
                for i, key in enumerate(("hits", "notes", "extra_touches", "broken_holds")):
                    counts[family][i] += result[key]
            report["arms"][label] = {"rows": rows, "family_hits_notes_extras_broken": dict(counts)}
            save(out, report)
            print(label, dict(counts), flush=True)


if __name__ == "__main__":
    main()
