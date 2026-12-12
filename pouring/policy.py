"""Format and limits of the learned pouring policy."""

import json
from pathlib import Path

import numpy as np


POLICY_PATH = Path(__file__).with_name("policy.json")
PARAMETER_NAMES = ("aim_x_m", "aim_y_m", "pour_height_m", "pitch_rad", "tendon_squeeze_rad")
SCALES = np.array((.045, .035, .038, .43, .18))
BASELINE = (0., 0., 0., 0., 0.)


def load_policy(path=POLICY_PATH):
    with Path(path).open() as stream:
        record = json.load(stream)
    if record["version"] != 1:
        raise ValueError(f"Unsupported pouring policy version {record['version']}")
    parameters = np.array([record["parameters"][name] for name in PARAMETER_NAMES], dtype=float)
    if not np.isfinite(parameters).all() or np.any(np.abs(parameters) > SCALES):
        raise ValueError("Pouring policy parameters are invalid or outside their actuator bounds.")
    return parameters
