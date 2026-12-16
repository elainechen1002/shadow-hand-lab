"""Watch the Shadow Hand pour from the bottle into the mug."""

import argparse
import json
from pathlib import Path
from queue import Empty, SimpleQueue
from time import monotonic, sleep

import mujoco
import mujoco.viewer
import numpy as np

from .feedback import FEEDBACK_POLICY, PAIRED_FLOWS, FeedbackTrial, Meter, paired_conditions
from .levels import draw_levels
from .model import MUG_CAPACITY, MUG_VOLUME_ML
from .policy import POLICY_PATH, load_policy
from .task import BOTTLE_STARTS, CONTROL_DT, CUP_STARTS, PourTask, Start, random_start, start_at


def watch(task, parameters, placement, rng, *, tilt, grip, once, meter=None):
    keys = SimpleQueue()
    display = mujoco.MjData(task.model)
    flow_cases = tuple(PAIRED_FLOWS)
    flow_case = 1  # Start with the slowdown.

    def on_key(key):
        if key in (ord("R"), ord("N")) or (meter is not None and key == ord("F")):
            keys.put(key)

    def update_display():
        display.qpos[:] = task.data.qpos
        display.qvel[:] = task.data.qvel
        display.ctrl[:] = task.data.ctrl
        mujoco.mj_forward(task.model, display)

    def restart():
        trial = None
        if meter is None:
            task.reset(placement)
        else:
            flow = flow_cases[flow_case]
            trial = FeedbackTrial(task, parameters, meter, placement, paired_conditions(PAIRED_FLOWS[flow]))
            print(f"Scale feedback · {flow}", flush=True)
        bx, by = placement.bottle
        cx, cy = placement.cup
        print(f"Table starts in metres · bottle ({bx:+.3f}, {by:+.3f}) · mug ({cx:+.3f}, {cy:+.3f})",
              flush=True)
        print(f"Pour target · half a mug, about {MUG_VOLUME_ML / 2:.0f} mL", flush=True)
        return trial

    def done():
        return task.done if trial is None else trial.done

    def advance():
        if trial is None:
            task.step(parameters, tilt=tilt, grip=grip)
            return
        phase = trial.controller.phase
        trial.step(tilt=tilt, grip=grip)
        if trial.controller.phase == "trim" and phase != "trim":
            fill = trial.scale.fill / MUG_CAPACITY
            print(f"Scale reads {fill:.1%} · finishing pour {trial.controller.n_trims}", flush=True)

    trial = restart()
    update_display()
    with mujoco.viewer.launch_passive(
        task.model, display, key_callback=on_key, show_left_ui=False, show_right_ui=False,
    ) as window:
        with window.lock():
            window.cam.lookat[:] = (.005, .002, .106)
            window.cam.distance = .79
            window.cam.azimuth = 85
            window.cam.elevation = -37
            window.opt.geomgroup[3] = 0
        start = monotonic() + .55
        close_after = None
        while window.is_running():
            frame = monotonic()
            try:
                key = keys.get_nowait()
            except Empty:
                key = None
            if key is not None:
                if key == ord("N"):
                    placement = random_start(rng)
                elif key == ord("F"):
                    flow_case = (flow_case + 1) % len(flow_cases)
                trial = restart()
                start = frame + .35
                close_after = None
            if frame >= start and not done():
                advance()
                if done():
                    result = task.result()
                    pickup = f"picked up {1000 * result.lift_height:.0f} mm" if result.picked_up else "pickup failed"
                    fill = result.cup / MUG_CAPACITY
                    print(f"{pickup} · mug {fill:.1%} full ({fill * MUG_VOLUME_ML:.0f} mL)"
                          f" · {result.bottle} parcels left in bottle · {result.spilled} spilled", flush=True)
                    close_after = frame + .65
            if once and close_after is not None and frame >= close_after:
                break
            with window.lock():
                update_display()
                caught, remaining, _ = task.water_counts()
                window.user_scn.ngeom = 0
                draw_levels(window.user_scn, display, caught, remaining)
            window.sync()
            sleep(max(0, frame + CONTROL_DT - monotonic()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, help="use a different checkpoint for the chosen controller")
    parser.add_argument("--feedback", action="store_true", help="show the trained controller responding to a flow change")
    parser.add_argument("--seed", type=int, help="make random placements repeatable")
    parser.add_argument("--bottle", type=int, choices=range(1, len(BOTTLE_STARTS) + 1),
                        help="use a reference bottle position for the first trial")
    parser.add_argument("--cup", type=int, choices=range(1, len(CUP_STARTS) + 1),
                        help="use a reference mug position for the first trial")
    parser.add_argument("--no-tilt", action="store_true", help="lift and carry the bottle upright")
    parser.add_argument("--no-grip", action="store_true", help="keep the hand open as a pickup control")
    parser.add_argument("--once", action="store_true", help="close the viewer after one episode")
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    placement = start_at(1, 1) if args.feedback and args.seed is None else random_start(rng)
    placement = Start(
        placement.bottle if args.bottle is None else BOTTLE_STARTS[args.bottle - 1],
        placement.cup if args.cup is None else CUP_STARTS[args.cup - 1],
    )
    meter = None
    if args.feedback:
        record = json.loads((args.policy or FEEDBACK_POLICY).read_text())
        chosen = next(item for item in record["policies"] if item["seed"] == record["selected_seed"])
        parameters = record["motion"]
        meter = Meter(**chosen["meter"])
    else:
        parameters = load_policy(args.policy or POLICY_PATH)
    if not args.once:
        controls = "R replays the trial · N samples new positions"
        if meter is not None:
            controls += " · F switches between slower and faster flow"
        print(controls, flush=True)
    watch(PourTask(), parameters, placement, rng, meter=meter,
          tilt=not args.no_tilt, grip=not args.no_grip, once=args.once)


if __name__ == "__main__":
    main()
