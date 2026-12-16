"""Format and limits of the learned pouring policy."""

import json
from pathlib import Path

import numpy as np


POLICY_PATH = Path(__file__).with_name("policy.json")
PARAMETER_NAMES = (
    "aim_x_m", "aim_y_m", "pour_height_m", "pitch_rad", "tendon_squeeze_rad",
    "grasp_y_m", "grasp_z_m", "thumb_lead_s", "cutoff_lead_particles",
)
SCALES = np.array((.045, .035, .038, .43, .18, .010, .012, .075, 20.))
BASELINE = (
    .0051319028, -.0040761672, -.0167390087, .2653795544, -.1479832069,
    .0009369418, -.0011244876, .0572932105, 0.,
)
POLICY_VERSION = 3


def load_policy(path=POLICY_PATH):
    with Path(path).open() as stream:
        record = json.load(stream)
    values = record["parameters"]
    if record["version"] == 2:
        values = {**values, "cutoff_lead_particles": 0.}
    elif record["version"] != POLICY_VERSION:
        raise ValueError("Expected a version 2 or 3 pouring policy.")
    parameters = np.array([values[name] for name in PARAMETER_NAMES], dtype=float)
    if not np.isfinite(parameters).all() or np.any(np.abs(parameters) > SCALES):
        raise ValueError("Pouring policy parameters are invalid or outside their actuator bounds.")
    return parameters
