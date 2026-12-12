"""Particle pouring with a contact-only Shadow Hand grip during each rollout."""

from dataclasses import dataclass
from itertools import product

import mujoco
import numpy as np

from .model import BOTTLE_MOUTH, MUG_RADIUS, MUG_RIM, WATER_COUNT, make_model


BOTTLE_STARTS = ((.029, -.067, .215), (.093, .048, .222), (.158, -.032, .244), (.067, .096, .241))
CUP_STARTS = ((-.202, -.079, 0.), (-.152, .071, 0.), (-.254, .028, 0.), (-.207, .111, 0.))
START_PAIRS = tuple(product(range(len(BOTTLE_STARTS)), range(len(CUP_STARTS))))
CONTROL_DT = .02
EPISODE_TIME = 2.8
SUCCESS_FILL = 0.75

PREGRASP_STEPS = 60
GRIP_SETTLE_STEPS = 125
FINGER_STRENGTH = .15
THUMB_POSE = (.727, 1.17, -.046, .205, -.046)


@dataclass(frozen=True)
class Start:
    bottle: tuple[float, float, float]
    cup: tuple[float, float, float]


def start_at(bottle_index, cup_index):
    return Start(BOTTLE_STARTS[bottle_index], CUP_STARTS[cup_index])


def jittered_start(pair, rng):
    start = start_at(*pair)
    return Start(
        tuple(np.asarray(start.bottle) + rng.uniform((-.018, -.018, -.008), (.018, .018, .008))),
        tuple(np.asarray(start.cup) + rng.uniform((-.018, -.018, 0.), (.018, .018, 0.))),
    )


@dataclass(frozen=True)
class Result:
    cup: int
    bottle: int
    spilled: int
    dropped: bool
    unstable: bool

    @property
    def success(self):
        return self.cup / WATER_COUNT >= SUCCESS_FILL and not (self.dropped or self.unstable)

    @property
    def reward(self):
        return (self.cup - 0.7 * self.spilled) / WATER_COUNT - float(self.dropped) - float(self.unstable)


def smoothstep(fraction):
    x = min(1.0, max(0.0, fraction))
    return x * x * (3 - 2 * x)


class PourTask:
    def __init__(self):
        self.model = make_model()
        self.data = mujoco.MjData(self.model)
        self.rig = self.data.body("wrist_rig")
        self.bottle = self.data.body("bottle")
        self.bottle_joint = self.data.joint("bottle_free")
        self.cup_id = self.model.body("mug").mocapid[0]
        self.weld = self.model.equality("pregrasp").id
        self.rig_joints = [self.model.joint(f"rig_{axis}").qposadr[0] for axis in ("x", "y", "z", "tilt")]
        self.rig_drives = [self.model.actuator(name).id for name in ("move_x", "move_y", "move_z", "tilt")]
        self.grip_drives = [self.model.actuator(f"rh_A_{digit}J0").id for digit in ("FF", "MF", "RF", "LF")]
        self.drop_bodies = [self.model.body(f"drop_{i:02d}").id for i in range(WATER_COUNT)]
        self.drop_joints = np.array([
            [self.model.joint(f"drop_{i:02d}_{axis}").qposadr[0] for axis in "xyz"]
            for i in range(WATER_COUNT)
        ])
        self.fill = np.array([
            ((index % 3 - 1) * .008, ((index // 3) % 2 - .5) * .008, -.058 + (index // 6) * .008)
            for index in range(WATER_COUNT)
        ])
        self.rig_origin = self.model.body("wrist_rig").pos.copy()
        self.frame_skip = round(CONTROL_DT / self.model.opt.timestep)
        self.horizon = round(EPISODE_TIME / CONTROL_DT)

        finger_drives = slice(len(self.rig_drives), None)
        self.model.actuator_gainprm[finger_drives, 0] = 4.0
        self.model.actuator_biasprm[finger_drives, 1] = -4.0

    def reset(self, start):
        mujoco.mj_resetData(self.model, self.data)
        self.data.mocap_pos[self.cup_id] = start.cup
        shifted = np.array(start.bottle) - self.rig_origin
        self.data.qpos[self.rig_joints[:3]] = shifted
        self.data.ctrl[self.rig_drives[:3]] = shifted
        self.bottle_joint.qpos[:3] = start.bottle
        self.data.qpos[self.drop_joints] = np.array(start.bottle) + self.fill

        for digit in ("FF", "MF", "RF", "LF"):
            for joint, angle in zip((3, 2, 1), (.015, 1.20, .93)):
                self.data.joint(f"rh_{digit}J{joint}").qpos[0] = angle
            self.data.actuator(f"rh_A_{digit}J3").ctrl[0] = .040
        for joint, angle in zip((5, 4, 3, 2, 1), THUMB_POSE):
            self.data.joint(f"rh_THJ{joint}").qpos[0] = angle
            self.data.actuator(f"rh_A_THJ{joint}").ctrl[0] = angle
        self.grip_ctrl = 1.20 + .93 + FINGER_STRENGTH
        self.data.ctrl[self.grip_drives] = self.grip_ctrl

        # Center the bottle while the pregrasp closes. All rollout steps use friction.
        self.data.eq_active[self.weld] = True
        mujoco.mj_step(self.model, self.data, nstep=PREGRASP_STEPS)
        self.data.eq_active[self.weld] = False
        mujoco.mj_step(self.model, self.data, nstep=GRIP_SETTLE_STEPS)
        mujoco.mj_kinematics(self.model, self.data)
        self.steps = 0
        self.start_pose = self.rig.xpos.copy()
        self.cup_position = self.data.mocap_pos[self.cup_id].copy()

    def step(self, parameters, *, tilt=True):
        """Actuate XYZ, wrist pitch and the four flexion tendons for one period."""
        aim_x, aim_y, pour_height, pitch, squeeze = parameters
        time = self.steps * CONTROL_DT
        transport = smoothstep(time / .72)
        tipping = smoothstep((time - .75) / .68) if tilt else 0.0

        target = self.cup_position + np.array((.068 + aim_x, aim_y, .202 + pour_height))
        wrist = self.start_pose + transport * (target - self.start_pose)
        self.data.ctrl[self.rig_drives[:3]] = wrist - self.rig_origin
        self.data.ctrl[self.rig_drives[3]] = tipping * (2.15 + pitch)
        self.data.ctrl[self.grip_drives] = self.grip_ctrl + transport * squeeze
        mujoco.mj_step(self.model, self.data, nstep=self.frame_skip)
        self.steps += 1

    @property
    def done(self):
        return self.steps >= self.horizon

    def result(self):
        mujoco.mj_kinematics(self.model, self.data)
        water = self.data.xpos[self.drop_bodies]
        cup = water - self.cup_position
        in_cup = ((cup[:, :2]**2).sum(axis=1) < MUG_RADIUS**2) & (cup[:, 2] >= .005) & (cup[:, 2] < MUG_RIM)
        relative = (water - self.bottle.xpos) @ self.bottle.xmat.reshape(3, 3)
        z = relative[:, 2]
        radius = np.interp(z, (.027, .048), (.030, .012))
        in_bottle = ((relative[:, :2]**2).sum(axis=1) < radius**2) & (z > -.066) & (z < BOTTLE_MOUTH)
        in_bottle &= ~in_cup
        caught, remaining = int(in_cup.sum()), int(in_bottle.sum())
        spilled = WATER_COUNT - caught - remaining
        dropped = np.linalg.norm(self.bottle.xpos - self.rig.xpos) > .10
        runtime = (PREGRASP_STEPS + GRIP_SETTLE_STEPS) * self.model.opt.timestep + self.steps * CONTROL_DT
        unstable = (
            np.any(self.data.warning.number)
            or not np.isfinite(self.data.qpos).all()
            or abs(self.data.time - runtime) > CONTROL_DT / 2
        )
        return Result(caught, remaining, spilled, bool(dropped), bool(unstable))

    def run(self, parameters, start, *, tilt=True):
        self.reset(start)
        while not self.done:
            self.step(parameters, tilt=tilt)
        return self.result()
