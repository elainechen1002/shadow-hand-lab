"""Reproducible training distributions and held-out perturbations."""

from dataclasses import replace

from .feedback import TARGETS
from .task import BOTTLE_XY, CUP_XY, Conditions, Start, random_start, start_at


FACTORS = (
    "flow", "starting volume", "bottle mass", "grip friction", "scale delay", "scale noise",
    "bottle pose", "mug pose", "bottle placement", "mug placement",
)


def random_case(rng, index, *, held_out=False):
    radius = 1. if held_out else .80

    def pose(width):
        return tuple(rng.uniform(-width * radius, width * radius, 2))

    return random_start(rng), Conditions(
        target=TARGETS[index % len(TARGETS)],
        initial_water=int(rng.integers(39 if held_out else 41, 51)),
        flow_before=rng.uniform(1. - .39 * radius, 1. + .39 * radius),
        flow_after=rng.uniform(1. - .39 * radius, 1. + .39 * radius),
        switch_time=rng.uniform(3.97, 4.68),
        mass_scale=rng.uniform(1. - .18 * radius, 1. + .18 * radius),
        grip_scale=rng.uniform(1. - .22 * radius, 1. + .22 * radius),
        bottle_pose_error=pose(.0015),
        mug_pose_error=pose(.004),
        sensor_delay=int(rng.integers(1, 6 if held_out else 5)),
        sensor_noise=rng.uniform(.14, .40 if held_out else .32),
        sensor_seed=int(rng.integers(2**31)),
    )


def factor_cases(factor):
    for index in range(9):
        start = start_at(index % 4, (index // 4 + 1) % 4)
        target = TARGETS[index % len(TARGETS)]
        condition = Conditions(target=target, initial_water=45, sensor_delay=2, sensor_noise=.20,
                               sensor_seed=720 + index)
        direction = (-1) ** (index // 3)
        if factor == "flow":
            condition = replace(condition, flow_before=1. + .40 * direction, flow_after=1. - .40 * direction,
                                switch_time=4.23)
        elif factor == "starting volume":
            condition = replace(condition, initial_water=(39, 44, 50)[index // 3])
        elif factor == "bottle mass":
            condition = replace(condition, mass_scale=1. + .19 * direction)
        elif factor == "grip friction":
            condition = replace(condition, grip_scale=1. - .24 * direction)
        elif factor == "scale delay":
            condition = replace(condition, sensor_delay=(1, 4, 6)[index // 3])
        elif factor == "scale noise":
            condition = replace(condition, sensor_noise=(.14, .29, .48)[index // 3])
        elif factor == "bottle pose":
            condition = replace(condition, bottle_pose_error=(.002 * direction, -.002 * direction))
        elif factor == "mug pose":
            condition = replace(condition, mug_pose_error=(-.005 * direction, .005 * direction))
        elif factor in ("bottle placement", "mug placement"):
            x = index % 2
            y = (index // 2) % 2
            if factor == "bottle placement":
                start = Start((BOTTLE_XY[0][x], BOTTLE_XY[1][y]), start.cup)
            else:
                start = Start(start.bottle, (CUP_XY[0][1 - x], CUP_XY[1][1 - y]))
        yield start, condition
