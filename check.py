"""Run the milestone checks without opening a viewer."""

import argparse
from math import degrees

import mujoco

from simulation import (
    ANGLE_TOLERANCE,
    CLICK,
    FINGERS,
    NOTCH_COUNT,
    SETTLE_SPEED,
    ClickTrial,
)


def print_results(results):
    print("Mode     Start     Target      Final       Peak     Last touch   Overshot  Fingers")
    for result in results:
        mode = "contact" if result.contact_enabled else "disabled"
        fingers = ", ".join(sorted(result.fingers)) or "none"
        overshot = "yes" if result.overshot else "no"
        touch = "—" if result.last_contact_angle is None else f"{result.last_contact_angle:.3f}°"
        print(
            f"{mode:8} {result.start_angle:7.3f}° {result.target_angle:9.3f}° "
            f"{result.angle:9.3f}° {result.peak:9.3f}° {touch:>12}   {overshot:8}  {fingers}"
        )
        if not result.contact_enabled:
            print(f"         Max drift with contact disabled: {result.max_drift:.3e}°")


def check_actuators(model):
    joints = {model.joint(name).id for pair in FINGERS.values() for name in pair}
    if (
        model.nu != len(joints)
        or set(model.actuator_trnid[:, 0]) != joints
        or set(model.actuator_trntype) != {int(mujoco.mjtTrn.mjTRN_JOINT)}
    ):
        return ["Expected one actuator on each finger joint."]
    return []


def check_trial(result):
    failures = []
    if result.external_force_seen:
        failures.append("direct external force was applied")
    if result.max_settle_error > ANGLE_TOLERANCE or result.max_settle_speed > SETTLE_SPEED:
        failures.append("dial did not stay settled at the expected notch")
    if result.overshot:
        failures.append("dial overshot the target angle")
    if result.contact_enabled:
        if result.minimum < result.start_angle - ANGLE_TOLERANCE:
            failures.append("dial moved backwards during the click")
        if result.fingers != {"index"}:
            failures.append("expected loaded contact from the index finger only")
        last_touch = result.last_contact_angle
        if last_touch is None or not (
            result.start_angle + degrees(CLICK) / 2 < last_touch < result.target_angle - ANGLE_TOLERANCE
        ):
            failures.append("finger did not release within the target detent's basin")
        if result.contacted_after_release:
            failures.append("fingertip still loaded the dial after retracting")
    else:
        if result.contact_pair_seen:
            failures.append("fingertip–peg contact appeared with collisions disabled")
        if result.max_drift > 1e-6:
            failures.append("dial drifted with fingertip collisions disabled")
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-notches", action="store_true", help="test contact at all 12 starting notches")
    args = parser.parse_args()

    starts = range(NOTCH_COUNT) if args.all_notches else (0, 2, 5, 8, 11)
    cases = [(notch, True) for notch in starts] + [(0, False)]
    trial = ClickTrial()
    failures = check_actuators(trial.model)
    results = []
    with trial.detents():
        for notch, contact_enabled in cases:
            trial.reset(notch, contact_enabled)
            while not trial.done:
                trial.step()
            result = trial.measurements
            results.append(result)
            for failure in check_trial(result):
                failures.append(f"notch {notch}, contact {'on' if contact_enabled else 'off'}: {failure}")
    print_results(results)
    for failure in failures:
        print(f"FAIL {failure}")
    if failures:
        return 1
    print(f"PASS ({len(results)} trials)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
