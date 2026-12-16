"""Run staged physical checks and compare policies on unseen tempo charts."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import mujoco
import numpy as np

from .charts import Chart, Note, STAGES, TEST_TEMPOS, held_out_charts
from .judge import FLICK_WINDOW
from .model import WRIST_JOINT, WRIST_LIMIT
from .play import FingerPolicy, Game, PARAMETERS, SCRIPT_WEIGHTS
from .train import CHECKPOINT, load_policy


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def success(judge, hits):
    score = judge.score
    return score.hits == hits and not (score.misses or score.extras or score.broken_holds or score.failed_flicks)


def flick_failure(note, result):
    direction = "toward" if note.direction == 1 else "away"
    if result.timing_ms is None:
        reason = "no onset"
    elif result.time - note.time - result.timing_ms / 1000 <= FLICK_WINDOW + 1e-9:
        reason = "contact lost"
    else:
        reason = "timed out"
    return f"{direction}/{reason}"


def physical_checks(game):
    controller = FingerPolicy(SCRIPT_WEIGHTS)
    model = game.model
    require(model.nu == 12 and model.nq == 17, "Unexpected finger controls or joint count.")
    wrist = model.joint(WRIST_JOINT)
    require(all(model.body(name).jntnum[0] == 0 for name in ("rh_forearm", "rh_palm"))
            and model.body("rh_wrist").jntnum[0] == 1,
            "Only the wrist pitch joint should move the palm relative to the forearm.")
    require(wrist.limited[0] and np.allclose(wrist.range, (-WRIST_LIMIT, WRIST_LIMIT)),
            "The wrist pitch range is missing or incorrect.")
    joint_drives = model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT
    require(not np.any(model.actuator_trnid[joint_drives, 0] == wrist.id), "The wrist must be passive.")
    reports = {}
    for name, chart in STAGES.items():
        judge = game.run(chart, controller)
        require(success(judge, len(chart.notes)), f"{name} failed: {judge.score.record()}")
        require(all(result.finger == chart.notes[result.index].lane for result in judge.results),
                f"{name} used the wrong finger for a lane.")
        require(not np.any(game.data.warning.number), f"MuJoCo reported a warning on {name}.")
        require(max(abs(game.wrist_min), abs(game.wrist_max)) <= WRIST_LIMIT,
                f"The wrist moved outside its pitch range on {name}.")
        require(game.wrist_max - game.wrist_min >= np.deg2rad(.25),
                f"The wrist scarcely moved on {name}.")
        reports[name] = {"score": judge.score.record(), "touches": [asdict(t) for t in judge.touches],
                         "results": [asdict(r) for r in sorted(judge.results, key=lambda r: r.index)],
                         "wrist_pitch_deg": np.round(np.rad2deg((game.wrist_min, game.wrist_max)), 3).tolist()}
        if name == "basics":
            chord = []
            for left, right in ((4, 5), (6, 7)):
                chord.append(round(1000 * abs(judge.results[left].time - judge.results[right].time), 4))
            require(max(chord) <= 1., "A chord landed on different simulation steps.")
            reports[name]["chord_skew_ms"] = chord
        if name == "signature":
            times = [touch.time for touch in judge.touches if touch.finger == 2]
            index = [touch.time for touch in judge.touches if touch.finger == 0]
            require(len(times) == 4 and len(index) == 2 and index[0] < times[0] < times[1] < times[2] < index[1],
                    "Signature did not hold the index across two separate ring contacts.")
            reports[name]["index_loaded_ms"] = round(1000 * (index[1] - index[0]), 3)
            reports[name]["ring_lift_ms"] = round(1000 * (times[2] - times[1]), 3)

    disabled = game.run(STAGES["signature"], controller, contact=False)
    require(disabled.score.hits == 0 and disabled.score.misses == 4 and not disabled.touches,
            "The signature scored without touchscreen contact.")
    reports["contact_disabled"] = {"score": disabled.score.record()}
    # Let the physical finger span two chart notes without releasing.
    frozen = Chart("A touch is not two taps", (Note(.8, 2), Note(1.1, 2)))
    held = Chart("Held control", (Note(.8, 2, "hold", .50),))
    trace = run_mismatched(game, frozen, held, controller)
    require(trace.score.hits == 1 and trace.score.misses == 1 and len(trace.touches) == 2,
            "A held contact scored as two taps.")
    reports["lift_required"] = {"score": trace.score.record()}
    actual = Chart("Hold target", (Note(.8, 0, "hold", .42),))
    early = Chart("Lift too early", (Note(.8, 0),))
    trace = run_mismatched(game, actual, early, controller)
    require(trace.score.broken_holds == 1 and trace.score.hits == 0, "Early lift was accepted as a hold.")
    reports["early_hold_release"] = {"score": trace.score.record()}
    actual = Chart("Flick target", (Note(.8, 0, "flick", direction=1),))
    reverse = Chart("Reverse direction", (Note(.8, 0, "flick", direction=-1),))
    trace = run_mismatched(game, actual, reverse, controller)
    require(trace.score.failed_flicks == 1 and trace.score.hits == 0, "Reverse displacement scored a flick.")
    reports["wrong_flick_direction"] = {"score": trace.score.record()}
    return reports


def run_mismatched(game, target, movement, controller):
    game.reset(target)
    game.notes = tuple(tuple(note for note in movement.notes if note.lane == lane) for lane in range(4))
    while not game.done:
        game.step(controller)
    return game.judge


def compare(game, policies, charts):
    records = {}
    for name, policy in policies.items():
        rows = {}
        for bpm in TEST_TEMPOS:
            chosen = [chart for chart in charts if chart.bpm == bpm]
            judges = []
            wrist_ranges = []
            for chart in chosen:
                judges.append(game.run(chart, policy))
                wrist_ranges.append((game.wrist_min, game.wrist_max))
            wrist_min, wrist_max = np.array(wrist_ranges).T
            attempts = [(j, result) for j in judges for result in j.results]
            errors = [abs(result.timing_ms) for _, result in attempts if result.outcome == "hit"]
            failures = {}
            flick_failures = {}
            for judge, result in attempts:
                note = judge.chart.notes[result.index]
                if result.outcome != "hit":
                    key = f"{note.kind}/{result.outcome}"
                    failures[key] = failures.get(key, 0) + 1
                    if note.kind == "flick":
                        key = flick_failure(note, result)
                        flick_failures[key] = flick_failures.get(key, 0) + 1
            rows[str(bpm)] = {
                "charts": len(chosen), "notes": sum(len(chart.notes) for chart in chosen),
                "hits": sum(j.score.hits for j in judges),
                "misses": sum(j.score.misses for j in judges),
                "extra_touches": sum(j.score.extras for j in judges),
                "broken_holds": sum(j.score.broken_holds for j in judges),
                "failed_flicks": sum(j.score.failed_flicks for j in judges),
                "timing_mae_ms": round(float(np.mean(errors)), 3) if errors else None,
                "timing_p95_ms": round(float(np.percentile(errors, 95)), 3) if errors else None,
                "wrist_pitch_deg": np.round(np.rad2deg((min(wrist_min), max(wrist_max))), 3).tolist(),
                "failures": failures,
                "flick_failures": flick_failures,
            }
        records[name] = rows
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--script-only", action="store_true")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--per-tempo", type=int, default=4)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.per_tempo < 1:
        parser.error("Use at least one chart per tempo.")
    game = Game()
    checks = physical_checks(game)
    for name, report in checks.items():
        print(name, report["score"])
    results = {"physical_checks": checks}
    if not args.script_only:
        policy = load_policy(args.checkpoint)
        signature = game.run(STAGES["signature"], policy)
        results["checkpoint_signature"] = signature.score.record()
        disabled = game.run(STAGES["signature"], policy, contact=False)
        require(disabled.score.hits == 0 and not disabled.touches, "The checkpoint scored without panel contact.")
        results["checkpoint_controls"] = {
            "contact_disabled": disabled.score.record(),
            "signature_touches": [asdict(touch) for touch in signature.touches],
        }
        print("checkpoint signature", results["checkpoint_signature"])
        print("checkpoint contact disabled", results["checkpoint_controls"]["contact_disabled"])
        policies = {"untrained": FingerPolicy(np.zeros(len(PARAMETERS))),
                    "trained": policy, "scripted": FingerPolicy(SCRIPT_WEIGHTS)}
        results["held_out"] = compare(game, policies, held_out_charts(args.per_tempo))
        for name, tempos in results["held_out"].items():
            for bpm, row in tempos.items():
                print(f"{name:9} {bpm} BPM  {row['hits']:3}/{row['notes']} hits  "
                      f"{row['extra_touches']} extra  {row['broken_holds']} broken holds  "
                      f"{row['failed_flicks']} failed flicks  {row['timing_mae_ms']} ms MAE")
    if args.output:
        args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
