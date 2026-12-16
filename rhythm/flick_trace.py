"""Record the measured motion behind each timed flick."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from math import degrees
from pathlib import Path
import shlex
import sys

import mujoco
import numpy as np

from .charts import STAGES, TEST_SEED, TEST_TEMPOS, generated_chart
from .dynamics import Dynamics, Factors
from .experiments.challenge_charts import CHALLENGE_FAMILIES, challenge_chart
from .experiments.holdout_charts import HOLDOUT_FAMILIES, holdout_chart
from .experiments.stress_charts import STRESS_FAMILIES, stress_chart
from .judge import FLICK_WINDOW, HIT_WINDOW
from .play import Game
from .train import CHECKPOINT, load_policy


def trace_chart(game, chart, policy, hold_events=None):
    game.reset(chart)
    times, contacts, pads, pitches, commands = [], [], [], [], []
    palm_positions, palm_rotations, loads = [], [], []
    palm = game.data.body("rh_palm")
    contact_force = np.zeros(6)
    while not game.done:
        times.append(game.time)
        pitches.append(degrees(game.wrist_pitch))
        game.step(policy)
        contacts.append(game.lanes)
        pads.append(game.data.site_xpos[game.pads].copy())
        commands.append(game.data.ctrl.reshape(4, 3).copy())
        palm_positions.append(palm.xpos.copy())
        palm_rotations.append(palm.xmat.reshape(3, 3).copy())
        normal_loads = np.zeros(4)
        for index, contact in enumerate(game.data.contact):
            panel, tip = contact.geom
            if tip == game.panel:
                panel, tip = tip, panel
            if panel == game.panel and tip in game.tips and contact.efc_address >= 0:
                mujoco.mj_contactForce(game.model, game.data, index, contact_force)
                normal_loads[game.tips[tip]] += contact_force[0]
        loads.append(normal_loads)
    times, contacts, pads, pitches, commands = map(np.asarray, (times, contacts, pads, pitches, commands))
    palm_positions, palm_rotations, loads = map(np.asarray, (palm_positions, palm_rotations, loads))
    records = []
    for result in game.judge.results:
        note = chart.notes[result.index]
        if hold_events is not None and note.kind == "hold":
            event = {"note": asdict(note), "result": asdict(result)}
            if result.outcome == "broken_hold":
                window = abs(times - result.time) <= .025 + 1e-9
                event["trace_columns"] = ["t_ms", "wrist_deg", "hold_lane", "hold_normal_n",
                                          "index_normal_n", "middle_normal_n", "ring_normal_n", "little_normal_n"]
                event["trace"] = np.round(np.column_stack((
                    1000 * (times[window] - result.time), pitches[window],
                    contacts[window, result.finger], loads[window, result.finger], loads[window],
                )), 6).tolist()
            hold_events.append(event)
        if note.kind != "flick":
            continue
        direction = "toward" if note.direction == 1 else "away"
        record = {"note": asdict(note), "direction": direction, "result": asdict(result)}
        if result.timing_ms is None:
            record["reason"] = "no_onset"
            lane = note.lane
            window = abs(times - note.time) <= .090 + 1e-9
            hit_window = abs(times - note.time) <= HIT_WINDOW + 1e-9
            in_lane = contacts[hit_window, lane] == lane
            record["in_lane_samples_in_hit_window"] = int(np.sum(in_lane))
            record["samples_in_hit_window"] = len(in_lane)
            record["trace_columns"] = ["t_ms", "lane", "pad_y_mm", "pad_z_mm", "wrist_deg",
                                       "proximal_command_rad", "distal_command_rad", "panel_load_n"]
            record["trace"] = np.round(np.column_stack((
                1000 * (times[window] - note.time), contacts[window, lane], 1000 * pads[window, lane, 1],
                1000 * pads[window, lane, 2], pitches[window], commands[window, lane, 1:], loads[window, lane],
            )), 6).tolist()
        else:
            onset = note.time + result.timing_ms / 1000
            finger = result.finger
            start = int(np.argmin(abs(times - onset)))
            end = int(np.argmin(abs(times - result.time)))
            window = slice(start, end + 1)
            same_lane = contacts[window, finger] == note.lane
            y_mm = 1000 * note.direction * (pads[window, finger, 1] - pads[start, finger, 1])
            # Keep the start palm transform fixed to separate finger motion
            # from the pitch-driven change in the moving palm transform.
            local = np.einsum("fi,fij->fj", pads[window, finger] - palm_positions[window], palm_rotations[window])
            fixed_palm_y_mm = 1000 * note.direction * ((local - local[0]) @ palm_rotations[start, 1])
            peak = int(np.argmax(np.where(same_lane, y_mm, -np.inf)))
            record.update({
                "elapsed_ms": round(1000 * (result.time - onset), 3),
                "max_contact_travel_mm": round(float(max(y_mm[same_lane])), 4),
                "wrist_onset_deg": round(float(pitches[start]), 4),
                "wrist_end_deg": round(float(pitches[end]), 4),
                "finger_travel_at_peak_mm": round(float(fixed_palm_y_mm[peak]), 4),
                "palm_travel_at_peak_mm": round(float((y_mm - fixed_palm_y_mm)[peak]), 4),
                "peak_panel_normal_load_n": round(float(max(loads[window, finger])), 4),
                "reason": "hit" if result.outcome == "hit" else
                          ("timed_out" if same_lane[-1] and result.time - onset > FLICK_WINDOW else "contact_lost"),
            })
            record["early_slide"] = []
            for milliseconds in (12, 20, 28, 36):
                time = onset + milliseconds / 1000
                if time > times[end]:
                    continue
                sample = int(np.argmin(abs(times[window] - time)))
                if same_lane[sample]:
                    record["early_slide"].append({"elapsed_ms": milliseconds,
                                                  "travel_mm": round(float(y_mm[sample]), 4),
                                                  "normal_load_n": round(float(loads[start + sample, finger]), 4)})
            if result.outcome != "hit":
                record["trace_columns"] = ["t_ms", "lane", "travel_mm", "pad_z_mm", "wrist_deg",
                                           "proximal_command_rad", "distal_command_rad",
                                           "finger_travel_mm", "palm_travel_mm", "panel_load_n"]
                record["trace"] = np.round(np.column_stack((
                    1000 * (times[window] - onset), contacts[window, finger], y_mm,
                    1000 * pads[window, finger, 2], pitches[window],
                    commands[window, finger, 1], commands[window, finger, 2],
                    fixed_palm_y_mm, y_mm - fixed_palm_y_mm, loads[window, finger],
                )), 6).tolist()
        records.append(record)
    return game.judge.score.record(), records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=4)
    parser.add_argument("--profile", type=json.loads, default={})
    parser.add_argument("--case", nargs=2, type=int, action="append", metavar=("BPM", "SEED"))
    parser.add_argument("--phrases", type=int, default=5)
    parser.add_argument("--family", choices=("standard", *STRESS_FAMILIES, *CHALLENGE_FAMILIES, *HOLDOUT_FAMILIES),
                        default="standard")
    parser.add_argument("--friction-factor", type=float, default=1.)
    parser.add_argument("--wrist-stiffness-factor", type=float, default=1.)
    parser.add_argument("--timestep-ms", type=float)
    args = parser.parse_args()
    if args.trials < 1 or args.phrases < 1:
        parser.error("--trials and --phrases must be positive")
    policy, game = load_policy(args.checkpoint).configure_flicks(args.profile), Game()
    factors = Factors(args.friction_factor, args.wrist_stiffness_factor,
                      timestep_s=None if args.timestep_ms is None else args.timestep_ms / 1000.)
    Dynamics(game).apply(factors)
    signature = game.run(STAGES["signature"], policy).score.record()
    charts = []
    cases = args.case or [(bpm, TEST_SEED + bpm * 1000 + index)
                         for bpm in TEST_TEMPOS for index in range(args.trials)]
    for bpm, seed in cases:
        rng = np.random.default_rng(seed)
        if args.family == "standard":
            chart = generated_chart(rng, bpm, phrases=args.phrases)
        elif args.family in CHALLENGE_FAMILIES:
            chart = challenge_chart(rng, bpm, args.family, args.phrases)
        elif args.family in HOLDOUT_FAMILIES:
            chart = holdout_chart(rng, bpm, args.family, args.phrases)
        else:
            chart = stress_chart(rng, bpm, args.family, args.phrases)
        holds = []
        score, flicks = trace_chart(game, chart, policy, holds)
        charts.append({"bpm": bpm, "seed": seed, "notes": len(chart.notes),
                       "score": score, "flicks": flicks, "holds": holds})
    output = {"checkpoint_sha256": sha256(args.checkpoint.read_bytes()).hexdigest(),
              "profile": args.profile,
              "factors": asdict(factors),
              "family": args.family,
              "command": shlex.join([sys.executable, "-m", "rhythm.flick_trace", *sys.argv[1:]]),
              "signature": signature, "charts": charts}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_name(f".{args.output.name}.partial")
    partial.write_text(json.dumps(output, separators=(",", ":")) + "\n")
    partial.replace(args.output)
    print("Signature", signature)
    print("Held-out hits", sum(row["score"]["hits"] for row in charts), "/", sum(row["notes"] for row in charts))
    for row in charts:
        for flick in row["flicks"]:
            if flick["reason"] != "hit":
                print(row["bpm"], row["seed"], flick["note"]["lane"], flick["direction"], flick["reason"],
                      "contact travel mm", flick.get("max_contact_travel_mm"),
                      "elapsed ms", flick.get("elapsed_ms"),
                      "wrist deg", (flick.get("wrist_onset_deg"), flick.get("wrist_end_deg")),
                      "onset error ms", round(flick["result"]["timing_ms"] or 0, 2))


if __name__ == "__main__":
    main()
