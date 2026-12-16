"""Verify tabletop pickup and half-mug pours on reference and random placements."""

import argparse
from pathlib import Path

import mujoco
import numpy as np

from .model import MUG_CAPACITY, MUG_VOLUME_ML, WATER_COUNT
from .policy import BASELINE, POLICY_PATH, load_policy
from .task import FILL_TOLERANCE, START_PAIRS, TARGET_FILL, PourTask, random_start, start_at


def collect(task, parameters, starts, *, tilt=True, grip=True):
    return [task.run(parameters, start, tilt=tilt, grip=grip) for start in starts]


def show(label, results):
    size = len(results)
    fills = [result.cup / MUG_CAPACITY for result in results]
    spilled = sum(result.spilled for result in results)
    retained = sum(result.bottle for result in results) / size
    pickups = sum(result.picked_up for result in results)
    success = sum(result.success for result in results)
    drops = sum(result.dropped for result in results)
    print(f"{label:23} {np.mean(fills):6.1%}     {min(fills):5.1%}–{max(fills):5.1%}    "
          f"{spilled:4}      {retained:5.1f}    {pickups:2}/{size:<2}    {success:2}/{size:<2}      {drops:2}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, default=POLICY_PATH)
    parser.add_argument("--seed", type=int, default=983, help="random seed for held-out placements")
    parser.add_argument("--episodes", type=int, default=24, help="number of held-out start pairs")
    parser.add_argument("--per-start", action="store_true", help="print held-out positions and outcomes")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")

    trained = load_policy(args.policy)
    task = PourTask()
    vessel_joints = [task.model.joint(name) for name in ("bottle_free", "mug_free")]
    if task.model.neq or any(joint.type[0] != mujoco.mjtJoint.mjJNT_FREE for joint in vessel_joints):
        print("FAIL Expected two free-standing vessels without constraints.")
        return 1
    nominal_starts = [start_at(*pair) for pair in START_PAIRS]
    rng = np.random.default_rng(args.seed)
    test_starts = [random_start(rng) for _ in range(args.episodes)]

    nominal = collect(task, trained, nominal_starts)
    baseline = collect(task, BASELINE, test_starts)
    held_out = collect(task, trained, test_starts)
    upright = collect(task, trained, test_starts, tilt=False)
    open_hand = collect(task, trained, test_starts[:4], tilt=False, grip=False)
    print(f"Target {TARGET_FILL}/{MUG_CAPACITY} parcels (50%, about {MUG_VOLUME_ML / 2:.0f} mL)"
          f" · tolerance ±{FILL_TOLERANCE} parcels · starts with {WATER_COUNT} parcels")
    print("Policy                 Mean fill    Fill range     Spilled   Left avg  Pickups  Success   Drops")
    show("Trained, reference", nominal)
    show("Zero lead, held-out", baseline)
    show("Trained, held-out", held_out)
    show("No tilt, held-out", upright)
    show("Open hand control", open_hand)

    heights = [r.lift_height for r in held_out if r.picked_up]
    if heights:
        print(f"Held-out measured lift: {1000 * min(heights):.1f}–{1000 * max(heights):.1f} mm before transport.")

    if args.per_start:
        print("\nCase   Bottle x,y (m)   Mug x,y (m)      Lift mm     Fill   Spilled")
        for case, (start, result) in enumerate(zip(test_starts, held_out), 1):
            bx, by = start.bottle
            cx, cy = start.cup
            print(f"{case:4}   {bx:+.3f}, {by:+.3f}   {cx:+.3f}, {cy:+.3f}"
                  f"    {1000 * result.lift_height:7.1f}   {result.cup / MUG_CAPACITY:6.1%}  {result.spilled:2}")

    checked = nominal + held_out + upright + open_hand
    if any(not result.started_on_table or result.unstable for result in checked):
        print("FAIL Expected table-supported starts and stable physics.")
        return 1
    if any(not result.picked_up or result.dropped for result in nominal + held_out + upright):
        print("FAIL The hand missed a pickup or dropped the bottle.")
        return 1
    if any(result.cup or result.bottle != WATER_COUNT for result in upright):
        print("FAIL Water escaped during the upright lift and transport.")
        return 1
    if any(r.picked_up or abs(r.lift_height) > .010 or r.bottle != WATER_COUNT for r in open_hand):
        print("FAIL The open-hand control displaced the bottle vertically or lost water.")
        return 1
    if sum(result.success for result in held_out) < .90 * len(held_out):
        print("FAIL Fewer than 90% of held-out pours reached half full within tolerance and without spills.")
        return 1
    if np.mean([r.reward for r in held_out]) <= np.mean([r.reward for r in baseline]):
        print("FAIL Training did not improve on the zero-lead policy.")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
