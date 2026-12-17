"""Map bounded motion settings to the policy search's unit interval."""

import numpy as np


class MotionSearch:
    def __init__(self, profile, bounds):
        self.names = tuple(sorted(bounds))
        if any(len(bounds[name]) != 2 for name in self.names):
            raise ValueError("Each learned motion setting requires exactly two bounds.")
        self.lower = np.array([bounds[name][0] for name in self.names], dtype=float)
        self.upper = np.array([bounds[name][1] for name in self.names], dtype=float)
        if any(name not in profile or isinstance(profile[name], bool) for name in self.names):
            raise ValueError("Every learned motion setting needs a numeric warm-start value.")
        self.start = np.array([profile[name] for name in self.names], dtype=float)
        if (not np.isfinite(self.lower).all() or not np.isfinite(self.upper).all()
                or not np.isfinite(self.start).all() or np.any(self.lower >= self.upper)
                or np.any(self.start < self.lower) or np.any(self.start > self.upper)):
            raise ValueError("Motion bounds must be finite, ordered, and include each warm-start value.")
        self.initial = 2 * (self.start - self.lower) / (self.upper - self.lower) - 1

    def decode(self, weights):
        values = self.lower + (self.upper - self.lower) * (weights + 1) / 2
        values = np.where(weights == self.initial, self.start, values)
        return dict(zip(self.names, values.tolist(), strict=True))
