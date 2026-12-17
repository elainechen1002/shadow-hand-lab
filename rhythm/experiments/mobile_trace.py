"""Save substep fingertip, contact force, and carriage traces for one five-lane replay."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shlex
import sys

import mujoco
import numpy as np

from ..dynamics import Dynamics, Factors
from ..evaluate import flick_failure
from ..mobile_evaluate import GENERATORS
from ..model import FINGERS, MOBILE_LANE_COUNT
from ..play import Game
from ..train import MOBILE_CHECKPOINT, load_policy, save


def trace(game, chart, policy):
    game.reset(chart)
    records = []
    force = np.zeros(6)
    while not game.done:
        time = game.time
        game.step(policy)
        normal_force = np.zeros(len(FINGERS))
        for contact_index in range(game.data.ncon):
            contact = game.data.contact[contact_index]
            if game.panel not in contact.geom or contact.efc_address < 0:
                continue
            fingertip = next((game.tips[geom] for geom in contact.geom if geom in game.tips), None)
            if fingertip is not None:
                mujoco.mj_contactForce(game.model, game.data, contact_index, force)
                normal_force[fingertip] += force[0]
        records.append((
            time, game.lanes, game.data.site_xpos[game.pads].copy(), normal_force,
            game.wrist_pitch, game.data.qpos[game.slide_qpos], game.data.qvel[game.slide_dof],
            game.data.ctrl.copy(),
        ))
    names = ("sample_time_s", "contact_lanes", "pad_position_m", "normal_force_n", "wrist_pitch_rad",
             "slide_position_m", "slide_speed_mps", "actuator_targets")
    return dict(zip(names, map(np.asarray, zip(*records, strict=True)), strict=True))


def events(game, chart, samples):
    time = samples["sample_time_s"]
    for result in sorted(game.judge.results, key=lambda result: result.index):
        note = chart.notes[result.index]
        row = {**asdict(result), "note": asdict(note)}
        row["failure"] = None
        if result.outcome != "hit":
            row["failure"] = (flick_failure(note, result) if note.kind == "flick"
                              else f"{note.kind}/{result.outcome}")
        if result.finger is not None:
            finger = result.finger
            onset = note.time + result.timing_ms / 1000
            start = int(np.argmin(np.abs(time - onset)))
            stop = int(np.argmin(np.abs(time - result.time))) + 1
            loaded = samples["contact_lanes"][start:stop, finger] == note.lane
            pitch = samples["wrist_pitch_rad"][start:stop]
            forces = samples["normal_force_n"][start:stop, finger]
            row.update({
                "finger_name": FINGERS[finger],
                "onset_s": onset,
                "duration_ms": 1000 * (result.time - onset),
                "onset_contact_force_n": float(forces[0]),
                "minimum_loaded_normal_force_n": float(np.min(forces[loaded])) if np.any(loaded) else None,
                "wrist_pitch_range_deg": np.degrees([np.min(pitch), np.max(pitch)]).tolist(),
                "slide_at_onset_mm": 1000 * float(samples["slide_position_m"][start]),
            })
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=MOBILE_CHECKPOINT)
    parser.add_argument("--family", choices=GENERATORS, required=True)
    parser.add_argument("--bpm", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--friction", type=float, default=1.)
    parser.add_argument("--wrist-stiffness", type=float, default=1.)
    parser.add_argument("--timestep-ms", type=float)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.bpm <= 0 or args.seed < 0:
        parser.error("Use a positive tempo and a nonnegative seed.")
    factors = Factors(args.friction, args.wrist_stiffness,
                      timestep_s=None if args.timestep_ms is None else args.timestep_ms / 1000.)
    chart = GENERATORS[args.family](np.random.default_rng(args.seed), args.bpm)
    game = Game(MOBILE_LANE_COUNT)
    Dynamics(game).apply(factors)
    data = trace(game, chart, load_policy(args.checkpoint))
    rows = list(events(game, chart, data))
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "samples.npz", **data)
    save(args.out / "events.json", {
        "family": args.family, "bpm": args.bpm, "seed": args.seed, "factors": asdict(factors),
        "checkpoint": str(args.checkpoint), "score": game.judge.score.record(), "events": rows,
        "touches": [asdict(touch) for touch in game.judge.touches],
        "command": shlex.join([sys.executable, "-m", __spec__.name, *sys.argv[1:]]),
    })
    for row in rows:
        if row["failure"] is not None:
            print(json.dumps(row))


if __name__ == "__main__":
    main()
