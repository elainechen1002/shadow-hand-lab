"""Evaluate the pouring policy on every start pair and on held-out positions."""

import argparse
from pathlib import Path

import numpy as np

from .model import WATER_COUNT
from .policy import BASELINE, POLICY_PATH, load_policy
from .task import START_PAIRS, PourTask, jittered_start, start_at


def collect(task, parameters, starts, *, tilt=True):
    return [task.run(parameters, start, tilt=tilt) for start in starts]


def show(label, results):
    size = len(results)
    caught = sum(result.cup for result in results)
    spilled = sum(result.spilled for result in results)
    retained = sum(result.bottle for result in results)
    success = sum(result.success for result in results)
    drops = sum(result.dropped for result in results)
    warnings = sum(result.unstable for result in results)
    count = size * WATER_COUNT
    print(f"{label:23} {caught / count:6.1%}   {spilled / count:6.1%}   {retained / count:6.1%}"
          f"     {success:2}/{size:<2}     {drops:2}      {warnings:2}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, default=POLICY_PATH)
    parser.add_argument("--seed", type=int, default=983, help="random seed for held-out placements")
    parser.add_argument("--per-start", action="store_true", help="print the result for each start combination")
    args = parser.parse_args()
    trained = load_policy(args.policy)
    task = PourTask()
    nominal_starts = [start_at(*pair) for pair in START_PAIRS]
    rng = np.random.default_rng(args.seed)
    test_starts = [jittered_start(pair, rng) for pair in START_PAIRS]

    nominal = collect(task, trained, nominal_starts)
    baseline = collect(task, BASELINE, test_starts)
    held_out = collect(task, trained, test_starts)
    untilted = collect(task, trained, test_starts, tilt=False)
    print("Policy                      Cup    Spilled   Bottle   Success    Drops  Unstable")
    show("Trained, nominal", nominal)
    show("Untrained, held-out", baseline)
    show("Trained, held-out", held_out)
    show("No tilt, held-out", untilted)

    if args.per_start:
        print("\nBottle  Cup   Nominal cup   Held-out cup   Held-out spilled")
        for (bottle, cup), default, test in zip(START_PAIRS, nominal, held_out):
            print(f"  {bottle + 1}      {cup + 1}       {default.cup:2}/{WATER_COUNT}         "
                  f"{test.cup:2}/{WATER_COUNT}              {test.spilled:2}/{WATER_COUNT}")

    if any(result.dropped or result.unstable for result in nominal + held_out + untilted):
        print("FAIL The trained or no-tilt runs included a dropped bottle or an unstable simulation.")
        return 1
    if any(result.bottle != WATER_COUNT for result in untilted):
        print("FAIL Water escaped the upright bottle.")
        return 1
    if sum(result.success for result in held_out) < 3 * len(held_out) / 4:
        print("FAIL Fewer than 75% of held-out trials reached the 75% cup-fill target.")
        return 1
    if np.mean([r.reward for r in held_out]) <= np.mean([r.reward for r in baseline]):
        print("FAIL The trained policy did not improve on the baseline.")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
