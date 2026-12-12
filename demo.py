"""Show the Shadow Hand clicking the dial in MuJoCo's local viewer."""

import argparse
import sys
from threading import Event
from time import monotonic, sleep

import mujoco
import mujoco.viewer

from check import print_results
from simulation import NOTCH_COUNT, ClickTrial


def run_demo(trial, once):
    replay = Event()
    toggle_contact = Event()

    def on_key(key):
        if key == ord("R"):
            replay.set()
        if key == ord("C"):
            toggle_contact.set()

    # Render from a separate state so mouse perturbations cannot move the trial dial.
    display = mujoco.MjData(trial.model)

    def update_display():
        display.qpos[:] = trial.data.qpos
        display.qvel[:] = trial.data.qvel
        display.ctrl[:] = trial.data.ctrl
        mujoco.mj_forward(trial.model, display)

    update_display()
    with mujoco.viewer.launch_passive(
        trial.model, display, key_callback=on_key, show_left_ui=False, show_right_ui=False
    ) as window:
        with window.lock():
            window.cam.lookat[:] = (0.178, 0.006, 0.034)
            window.cam.distance = 0.68
            window.cam.azimuth = 81
            window.cam.elevation = -57
        steps_per_frame = round(1 / (60 * trial.dt))
        start_at = monotonic() + 0.60
        finish_at = None
        while window.is_running():
            now = monotonic()
            if replay.is_set() or toggle_contact.is_set():
                replay.clear()
                result = trial.measurements
                enabled = result.contact_enabled
                if toggle_contact.is_set():
                    toggle_contact.clear()
                    enabled = not enabled
                trial.reset(result.start_notch, enabled)
                start_at = now + 0.20
                finish_at = None
            if now >= start_at and not trial.done:
                for _ in range(min(steps_per_frame, trial.total_steps - trial.steps)):
                    trial.step()
                if trial.done:
                    print_results([trial.measurements])
                    sys.stdout.flush()
                    finish_at = now + 0.75
            if once and finish_at is not None and now >= finish_at:
                break
            with window.lock():
                update_display()
            window.sync()
            sleep(max(0.0, now + steps_per_frame * trial.dt - monotonic()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, choices=range(NOTCH_COUNT), default=0, metavar="NOTCH",
                        help="starting notch, between 0 and 11 (default: 0)")
    parser.add_argument("--no-contact", action="store_true", help="disable fingertip collisions")
    parser.add_argument("--once", action="store_true", help="close the window after one trial")
    args = parser.parse_args()

    trial = ClickTrial(args.start, not args.no_contact)
    if not args.once:
        print("Press R to replay or C to toggle fingertip contact and replay. Close the window to quit.", flush=True)
    with trial.detents():
        run_demo(trial, args.once)


if __name__ == "__main__":
    main()
