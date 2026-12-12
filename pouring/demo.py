"""Watch the learned Shadow Hand pouring policy in the local MuJoCo viewer."""

import argparse
from pathlib import Path
from queue import Empty, SimpleQueue
from time import monotonic, sleep

import mujoco
import mujoco.viewer

from .model import WATER_COUNT
from .policy import BASELINE, POLICY_PATH, load_policy
from .task import BOTTLE_STARTS, CONTROL_DT, CUP_STARTS, PourTask, start_at


def watch(task, parameters, bottle, cup, no_tilt, once):
    keys = SimpleQueue()
    display = mujoco.MjData(task.model)

    def on_key(key):
        if key in (ord("R"), ord("N")):
            keys.put(key)

    def update_display():
        display.qpos[:] = task.data.qpos
        display.qvel[:] = task.data.qvel
        display.ctrl[:] = task.data.ctrl
        display.mocap_pos[:] = task.data.mocap_pos
        mujoco.mj_forward(task.model, display)

    def restart():
        task.reset(start_at(bottle, cup))
        print(f"Bottle start {bottle + 1} · cup start {cup + 1}", flush=True)

    restart()
    update_display()
    with mujoco.viewer.launch_passive(
        task.model, display, key_callback=on_key, show_left_ui=False, show_right_ui=False,
    ) as window:
        with window.lock():
            window.cam.lookat[:] = (-.02, .012, .13)
            window.cam.distance = .69
            window.cam.azimuth = 85
            window.cam.elevation = -31
            window.opt.geomgroup[3] = 0
        start = monotonic() + .5
        close_after = None
        while window.is_running():
            frame = monotonic()
            try:
                key = keys.get_nowait()
            except Empty:
                key = None
            if key is not None:
                if key == ord("N"):
                    cup = (cup + 1) % len(CUP_STARTS)
                    if cup == 0:
                        bottle = (bottle + 1) % len(BOTTLE_STARTS)
                restart()
                start = frame + .25
                close_after = None
            if frame >= start and not task.done:
                task.step(parameters, tilt=not no_tilt)
                if task.done:
                    result = task.result()
                    print(f"Cup {result.cup}/{WATER_COUNT} · bottle {result.bottle} · spilled {result.spilled}", flush=True)
                    close_after = frame + .6
            if once and close_after is not None and frame >= close_after:
                break
            with window.lock():
                update_display()
            window.sync()
            sleep(max(0, frame + CONTROL_DT - monotonic()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, default=POLICY_PATH)
    parser.add_argument("--bottle", type=int, choices=range(1, len(BOTTLE_STARTS) + 1), default=1)
    parser.add_argument("--cup", type=int, choices=range(1, len(CUP_STARTS) + 1), default=1)
    parser.add_argument("--no-tilt", action="store_true", help="run the upright control trial")
    parser.add_argument("--once", action="store_true", help="close the window after one episode")
    args = parser.parse_args()
    parameters = BASELINE if args.no_tilt else load_policy(args.policy)
    if not args.once:
        print("Press R to replay or N for the next start pair.", flush=True)
    watch(PourTask(), parameters, args.bottle - 1, args.cup - 1, args.no_tilt, args.once)


if __name__ == "__main__":
    main()
