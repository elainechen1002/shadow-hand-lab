"""Open-loop motion for the fixed-wrist Shadow Hand."""

from math import acos, atan2, cos, hypot, sin, sqrt

import mujoco
import numpy as np


FINGER_JOINTS = {
    "index": tuple(f"rh_FFJ{i}" for i in (4, 3, 2, 1)),
    "middle": tuple(f"rh_MFJ{i}" for i in (4, 3, 2, 1)),
    "ring": tuple(f"rh_RFJ{i}" for i in (4, 3, 2, 1)),
    "little": tuple(f"rh_LFJ{i}" for i in (5, 4, 3, 2, 1)),
    "thumb": tuple(f"rh_THJ{i}" for i in (5, 4, 3, 2, 1)),
}

APPROACH_TIME = 0.55
PUSH_TIME = 0.80
RETRACT_TIME = 0.25
RETRACT_END = APPROACH_TIME + PUSH_TIME + RETRACT_TIME

START_AZIMUTH = -0.28
END_AZIMUTH = 0.115
PARK_RADIUS, PARK_HEIGHT = 0.060, 0.077
PUSH_RADIUS, PUSH_HEIGHT = 0.078, 0.050


def smoothstep(fraction):
    x = min(max(fraction, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def index_path(time):
    """Lower into a gap, sweep behind the peg, then lift inward."""
    if time < APPROACH_TIME:
        blend = smoothstep(time / APPROACH_TIME)
        angle = START_AZIMUTH
    elif time < APPROACH_TIME + PUSH_TIME:
        blend = 1.0
        sweep = smoothstep((time - APPROACH_TIME) / PUSH_TIME)
        angle = START_AZIMUTH + sweep * (END_AZIMUTH - START_AZIMUTH)
    else:
        blend = 1.0 - smoothstep((time - APPROACH_TIME - PUSH_TIME) / RETRACT_TIME)
        angle = END_AZIMUTH
    radius = PARK_RADIUS + blend * (PUSH_RADIUS - PARK_RADIUS)
    height = PARK_HEIGHT + blend * (PUSH_HEIGHT - PARK_HEIGHT)
    return np.array((radius * cos(angle), radius * sin(angle), height))


class ShadowHandController:
    def __init__(self, model, data):
        self.index_actuators = [model.actuator(f"rh_A_FFJ{i}").id for i in (4, 3, 0)]
        self.index_positions = [model.joint(name).qposadr[0] for name in FINGER_JOINTS["index"]]
        self.index_limits = model.actuator_ctrlrange[self.index_actuators]
        self.retract_step = round(RETRACT_END / model.opt.timestep)
        mujoco.mj_kinematics(model, data)
        knuckle = data.body("rh_ffknuckle")
        self.knuckle = knuckle.xpos.copy()
        self.knuckle_rotation = knuckle.xmat.reshape(3, 3).copy()
        self.link_lengths = (
            model.body("rh_ffmiddle").pos[2],
            model.body("rh_ffdistal").pos[2],
            0.024,  # center of the rounded contact region, along the distal link
        )
        self.index_commands = np.array([
            self.index_ik(index_path(step * model.opt.timestep))
            for step in range(self.retract_step + 1)
        ])

    def index_ik(self, target):
        x, y, z = self.knuckle_rotation.T @ (target - self.knuckle)
        abduction = atan2(-x, z)
        forward, down = hypot(x, z), -y
        proximal, middle, distal = self.link_lengths

        # Use equal flexion for the reference pose of the two tendon-coupled joints.
        # Squaring the planar reach gives a quadratic in cos(distal flexion).
        a = 4 * proximal * distal
        b = 2 * middle * (proximal + distal)
        c = proximal**2 + middle**2 + distal**2 - 2 * proximal * distal - forward**2 - down**2
        cosine = (-b + sqrt(b**2 - 4 * a * c)) / (2 * a)
        flexion = acos(min(max(cosine, 0.0), 1.0))
        unrotated_angle = atan2(
            middle * sin(flexion) + distal * sin(2 * flexion),
            proximal + middle * cos(flexion) + distal * cos(2 * flexion),
        )
        base_flexion = atan2(down, forward) - unrotated_angle
        return np.clip((abduction, base_flexion, 2 * flexion), *self.index_limits.T)

    def reset(self, data):
        # Park the other fingers in a static pose using their native transmissions.
        for digit in ("MF", "RF", "LF"):
            data.joint(f"rh_{digit}J3").qpos[0] = 1.05
            for joint in (2, 1):
                data.joint(f"rh_{digit}J{joint}").qpos[0] = 1.02
            data.actuator(f"rh_A_{digit}J3").ctrl[0] = 1.05
            data.actuator(f"rh_A_{digit}J0").ctrl[0] = 2.04

        for joint, angle in ((5, 0.20), (4, 0.12), (2, -0.12), (1, 0.55)):
            data.joint(f"rh_THJ{joint}").qpos[0] = angle
            data.actuator(f"rh_A_THJ{joint}").ctrl[0] = angle

        abduction, base, tendon = self.index_commands[0]
        data.qpos[self.index_positions] = abduction, base, tendon / 2, tendon / 2
        self.command(data, 0)

    def command(self, data, step):
        data.ctrl[self.index_actuators] = self.index_commands[min(step, self.retract_step)]
