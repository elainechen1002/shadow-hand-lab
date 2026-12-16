"""Matched mechanics sampling for controlled policy-search experiments."""

from dataclasses import dataclass

import numpy as np

from .dynamics import Factors


@dataclass(frozen=True)
class Domain:
    randomize_training: bool
    friction: tuple[float, float]
    wrist_stiffness: tuple[float, float]
    nominal_fraction: float = .5
    physics_timesteps_s: tuple[float, ...] = ()
    randomize_timestep: bool = False

    def __post_init__(self):
        if (type(self.randomize_training) is not bool or type(self.randomize_timestep) is not bool
                or not 0 <= self.nominal_fraction <= 1):
            raise ValueError("Specify whether to randomize and a nominal fraction in [0, 1].")
        for bounds in (self.friction, self.wrist_stiffness):
            lo, hi = bounds
            if not (0 < lo <= 1 <= hi and np.isfinite(hi)):
                raise ValueError("Mechanics bounds must be finite, positive, and include nominal.")
        if any(not np.isfinite(dt) or dt <= 0. for dt in self.physics_timesteps_s):
            raise ValueError("Physics timesteps must be finite and positive.")
        if self.randomize_timestep and not self.physics_timesteps_s:
            raise ValueError("List candidate physics timesteps before randomizing them.")

    def sample(self, count, seed, epoch, *, validation=False):
        if not self.randomize_training and not validation:
            return (Factors(),) * count
        # A separate stream keeps chart and optimizer randomness paired across arms.
        rng = np.random.default_rng([seed, epoch, 31841 if validation else 51631])
        nominal = round(self.nominal_fraction * count)
        perturbed = count - nominal
        friction = rng.uniform(*self.friction, size=perturbed)
        stiffness = rng.uniform(*self.wrist_stiffness, size=perturbed)
        chosen = (rng.choice(self.physics_timesteps_s, size=perturbed) if self.physics_timesteps_s
                  else (None,) * perturbed)
        timesteps = chosen if self.randomize_timestep or validation else (None,) * perturbed
        cases = [Factors()] * nominal + [Factors(f, w, timestep_s=dt) for f, w, dt in zip(friction, stiffness, timesteps)]
        return tuple(cases[index] for index in rng.permutation(count))
