"""Pick up a free-standing bottle and pour its contents through MuJoCo contact."""

from dataclasses import dataclass
from itertools import product
from math import sqrt

import mujoco
import numpy as np

from .model import (
    BOTTLE_REST, MUG_CAPACITY, MUG_FLOOR, MUG_RADIUS, MUG_RIM, WATER_BIT, WATER_COUNT, make_model,
)


BOTTLE_XY = ((.028, .167), (-.102, .109))
CUP_XY = ((-.268, -.137), (-.114, .123))
BOTTLE_STARTS = ((.037, -.079), (.100, .047), (.155, -.032), (.067, .090))
CUP_STARTS = ((-.202, -.079), (-.152, .071), (-.254, .028), (-.207, .111))
START_PAIRS = tuple(product(range(len(BOTTLE_STARTS)), range(len(CUP_STARTS))))
CONTROL_DT = .02
EPISODE_TIME = 5.90
TARGET_FILL = MUG_CAPACITY // 2
FILL_TOLERANCE = 2  # parcels

TABLE_SETTLE_STEPS = 60
APPROACH_TIME = .42
LOWER_TIME = .58
CLOSE_START, CLOSE_TIME = 1.08, .50
LIFT_START, LIFT_TIME = 1.66, .54
TRANSPORT_START, TRANSPORT_TIME = 2.46, .78
TILT_START, TILT_TIME = 3.30, .68
LAST_POUR_TIME, RETURN_TIME = 4.95, .46

HOME = np.array((.225, .015, .230))
THUMB_OPEN = np.array((0., .10, 0., 0., 0.))
THUMB_CLOSED = np.array((.727, 1.17, -.046, .205, -.046))
FINGER_GRIP = 2.28
PICKUP_CLEARANCE = .085


@dataclass(frozen=True)
class Start:
    bottle: tuple[float, float]
    cup: tuple[float, float]


@dataclass(frozen=True)
class Conditions:
    target: int = TARGET_FILL
    initial_water: int = WATER_COUNT
    flow_before: float = 1.
    flow_after: float = 1.
    switch_time: float = 4.05
    mass_scale: float = 1.
    grip_scale: float = 1.
    bottle_pose_error: tuple[float, float] = (0., 0.)
    mug_pose_error: tuple[float, float] = (0., 0.)
    sensor_delay: int = 0
    sensor_noise: float = 0.
    sensor_seed: int = 0
    refine_grasp: bool = False


def start_at(bottle_index, cup_index):
    return Start(BOTTLE_STARTS[bottle_index], CUP_STARTS[cup_index])


def random_start(rng):
    def sample(bounds):
        return tuple(rng.uniform(*interval) for interval in bounds)

    return Start(sample(BOTTLE_XY), sample(CUP_XY))


@dataclass(frozen=True)
class Result:
    cup: int
    bottle: int
    spilled: int
    started_on_table: bool
    picked_up: bool
    lift_height: float
    grasp_offset: float
    dropped: bool
    unstable: bool
    target: int = TARGET_FILL
    upright: bool = True

    @property
    def success(self):
        return (
            abs(self.cup - self.target) <= FILL_TOLERANCE and not self.spilled and self.upright
            and self.started_on_table and self.picked_up and not (self.dropped or self.unstable)
        )

    @property
    def reward(self):
        transfer = 1. - (abs(self.cup - self.target) + 2 * self.spilled) / self.target
        grasp_cost = 1.5 * self.grasp_offset if self.picked_up else 1.
        return transfer - grasp_cost - float(self.dropped) - float(self.unstable)


def smoothstep(fraction):
    x = min(1.0, max(0.0, fraction))
    return x * x * (3 - 2 * x)


class PourTask:
    def __init__(self):
        self.model = make_model()
        self.data = mujoco.MjData(self.model)
        self.rig = self.data.body("wrist_rig")
        self.bottle = self.data.body("bottle")
        self.mug = self.data.body("mug")
        self.mouth = self.data.site("bottle_mouth")
        self.bottle_joint = self.data.joint("bottle_free")
        self.mug_joint = self.data.joint("mug_free")

        self.table = self.model.geom("table").id
        self.bottle_shell = {self.model.geom(name).id for name in ("bottle_grip", "bottle_foot")}
        self.grip_geom = self.model.geom("bottle_grip").id
        self.nominal_friction = self.model.geom_friction[self.grip_geom, 0]
        self.nominal_mass = self.model.body_mass[self.bottle.id]
        self.nominal_inertia = self.model.body_inertia[self.bottle.id].copy()
        geom_roots = self.model.body_rootid[self.model.geom_bodyid]
        self.hand_geoms = set(np.flatnonzero(geom_roots == self.rig.id))
        self.mug_geoms = set(np.flatnonzero(geom_roots == self.mug.id))
        self.contact_force = np.empty(6)
        self.rig_joints = [self.model.joint(f"rig_{axis}").qposadr[0] for axis in ("x", "y", "z", "tilt")]
        self.tilt_joint = self.model.joint("rig_tilt").id
        self.tilt_dof = self.model.joint("rig_tilt").dofadr[0]
        self.rig_drives = [self.model.actuator(name).id for name in ("move_x", "move_y", "move_z", "tilt")]
        digits = ("FF", "MF", "RF", "LF")
        self.grip_drives = [self.model.actuator(f"rh_A_{digit}J0").id for digit in digits]
        self.base_drives = [self.model.actuator(f"rh_A_{digit}J3").id for digit in digits]
        self.thumb_drives = [self.model.actuator(f"rh_A_THJ{i}").id for i in (5, 4, 3, 2, 1)]
        self.thumb_joints = [self.model.joint(f"rh_THJ{i}").qposadr[0] for i in (5, 4, 3, 2, 1)]
        self.drop_bodies = [self.model.body(f"drop_{i:02d}").id for i in range(WATER_COUNT)]
        self.drop_joints = np.array([
            [self.model.joint(f"drop_{i:02d}_{axis}").qposadr[0] for axis in "xyz"]
            for i in range(WATER_COUNT)
        ])
        self.drop_dofs = self.model.jnt_dofadr[self.model.body_jntadr[self.drop_bodies]][:, None] + np.arange(3)
        self.drop_geoms = self.model.body_geomadr[self.drop_bodies]
        self.mouth_velocity = np.empty(6)
        self.rig_origin = self.model.body("wrist_rig").pos.copy()
        self.frame_skip = round(CONTROL_DT / self.model.opt.timestep)
        self.horizon = round(EPISODE_TIME / CONTROL_DT)
        self.lift_check_step = round(TRANSPORT_START / CONTROL_DT)

        hand_drives = slice(len(self.rig_drives), None)
        self.model.actuator_gainprm[hand_drives, 0] = 4.
        self.model.actuator_biasprm[hand_drives, 1] = -4.

    def reset(self, start, conditions=None, *, horizon=EPISODE_TIME):
        self.conditions = conditions if conditions is not None else Conditions()
        self.horizon = round(horizon / CONTROL_DT)
        lower_pitch = -.57 if self.conditions.refine_grasp else -.10
        self.model.jnt_range[self.tilt_joint, 0] = lower_pitch
        self.model.actuator_ctrlrange[self.rig_drives[3], 0] = lower_pitch
        self.model.geom_friction[self.grip_geom, 0] = self.nominal_friction * self.conditions.grip_scale
        mass = self.nominal_mass * self.conditions.mass_scale
        if self.model.body_mass[self.bottle.id] != mass:
            self.model.body_mass[self.bottle.id] = mass
            self.model.body_inertia[self.bottle.id] = self.nominal_inertia * self.conditions.mass_scale
            mujoco.mj_setConst(self.model, self.data)
        mujoco.mj_resetData(self.model, self.data)
        bottle_start = np.array((*start.bottle, BOTTLE_REST))
        self.bottle_joint.qpos[:3] = bottle_start
        self.mug_joint.qpos[:3] = (*start.cup, 0.)
        # Reserve inactive particle bodies off-screen until water exits the spout.
        self.data.qpos[self.drop_joints] = (2., 0., -1.)
        self.model.geom_contype[self.drop_geoms] = 0
        self.model.geom_conaffinity[self.drop_geoms] = 0
        self.released = 0
        self.flow_credit = 0.

        self.data.qpos[self.rig_joints[:3]] = HOME - self.rig_origin
        self.data.ctrl[self.rig_drives[:3]] = HOME - self.rig_origin
        self.data.qpos[self.thumb_joints] = THUMB_OPEN
        self.data.ctrl[self.thumb_drives] = THUMB_OPEN
        mujoco.mj_step(self.model, self.data, nstep=TABLE_SETTLE_STEPS)

        self.steps = 0
        self.bottle_start = self.bottle.xpos.copy()
        self.bottle_estimate = self.bottle_start.copy()
        self.bottle_estimate[:2] += self.conditions.bottle_pose_error
        self.grasp_estimate = self.bottle_start.copy()
        error_scale = .22 if self.conditions.refine_grasp else 1.
        self.grasp_estimate[:2] += error_scale * np.asarray(self.conditions.bottle_pose_error)
        supported, held, mug_supported = self.support()
        self.started_on_table = supported and mug_supported and not held
        self.picked_up = False
        self.lift_height = 0.
        self.grasp_offset = 0.
        self.dropped = False
        self.transport_origin = None
        self.return_start = None
        self.return_pitch = 0.

    def support(self):
        bottle_on_table = hand_on_bottle = mug_on_table = False
        for i, contact in enumerate(self.data.contact[:self.data.ncon]):
            if contact.efc_address < 0:
                continue
            geom1, geom2 = contact.geom
            if geom2 in self.bottle_shell:
                geom1, geom2 = geom2, geom1
            if ((geom1 == self.table and geom2 in self.mug_geoms)
                    or (geom2 == self.table and geom1 in self.mug_geoms)):
                mug_on_table = True
            elif geom1 in self.bottle_shell:
                if geom2 == self.table:
                    bottle_on_table = True
                elif geom2 in self.hand_geoms:
                    mujoco.mj_contactForce(self.model, self.data, i, self.contact_force)
                    hand_on_bottle |= self.contact_force[0] > .02
        return bottle_on_table, hand_on_bottle, mug_on_table

    def step(self, parameters, *, tilt=True, grip=True, pitch_command=None):
        """Command wrist position and finger joints. Both vessels move only from physics."""
        aim_x, aim_y, pour_height, pitch, squeeze, grasp_y, grasp_z, thumb_lead, cutoff_lead = parameters
        time = self.steps * CONTROL_DT
        if self.steps < self.lift_check_step:
            approach = smoothstep(time / APPROACH_TIME)
            descend = smoothstep((time - APPROACH_TIME) / LOWER_TIME)
            lift = smoothstep((time - LIFT_START) / LIFT_TIME)
            above = np.array((*self.bottle_estimate[:2], .202))
            grasp = self.grasp_estimate + (0., grasp_y, .014 + grasp_z)
            raised = np.array((*grasp[:2], .236))
            wrist = HOME + approach * (above - HOME) + descend * (grasp - above) + lift * (raised - grasp)
            flexion = smoothstep((time - CLOSE_START) / CLOSE_TIME) if grip else 0.
            oppose = smoothstep((time - CLOSE_START + .23 + thumb_lead) / CLOSE_TIME) if grip else 0.
            self.data.ctrl[self.thumb_drives] = THUMB_OPEN + oppose * (THUMB_CLOSED - THUMB_OPEN)
            self.data.ctrl[self.base_drives] = .040 * flexion
            self.data.ctrl[self.grip_drives] = flexion * (FINGER_GRIP + .5 * squeeze)
        else:
            transport = smoothstep((time - TRANSPORT_START) / TRANSPORT_TIME)
            target = self.cup_position + (.068 + aim_x, aim_y, .202 + pour_height)
            wrist = self.transport_origin + transport * (target - self.transport_origin)
            self.data.ctrl[self.grip_drives] = FINGER_GRIP + .5 * (1 + transport) * squeeze if grip else 0.

        tipping = 0.
        if tilt and self.picked_up and not self.dropped:
            tipping = (self.pour_pitch(time, 2.15 + pitch, cutoff_lead)
                       if pitch_command is None else pitch_command)
        if tilt and self.picked_up and not self.dropped and time >= TILT_START:
            # Track the outlet over the target while pitching down and back up.
            aligned = smoothstep((time - TILT_START) / .43)
            mouth_offset = self.mouth.xpos - self.rig.xpos
            # Account for the translation servo's lag as the wrist rotates about -Y.
            mouth_offset[0] -= .045 * self.data.qvel[self.tilt_dof] * mouth_offset[2]
            outlet_target = self.cup_position[:2] + (aim_x, aim_y)
            wrist[:2] += aligned * (outlet_target - mouth_offset[:2] - wrist[:2])
        self.data.ctrl[self.rig_drives[:3]] = wrist - self.rig_origin
        self.data.ctrl[self.rig_drives[3]] = tipping
        self.release_water()
        mujoco.mj_step(self.model, self.data, nstep=self.frame_skip)
        self.steps += 1
        if self.steps == self.lift_check_step:
            supported, held, _ = self.support()
            self.lift_height = float(self.bottle.xpos[2] - self.bottle_start[2])
            self.grasp_offset = float(np.linalg.norm(self.bottle.xpos - self.rig.xpos))
            self.picked_up = self.lift_height >= PICKUP_CLEARANCE and held and not supported
            self.transport_origin = wrist.copy()
            self.cup_position = self.mug.xpos.copy()
            self.cup_position[:2] += self.conditions.mug_pose_error
        if self.picked_up:
            self.dropped |= np.linalg.norm(self.bottle.xpos - self.rig.xpos) > .10

    @property
    def done(self):
        return self.steps >= self.horizon

    def pour_pitch(self, time, pitch, cutoff_lead):
        forward = pitch * smoothstep((time - TILT_START) / TILT_TIME)
        if time < TILT_START:
            return forward
        if self.return_start is None:
            cutoff = self.conditions.target - round(cutoff_lead)
            if self.released < cutoff and time < LAST_POUR_TIME:
                return forward
            self.return_start = time
            self.return_pitch = forward
        return self.return_pitch * (1 - smoothstep((time - self.return_start) / RETURN_TIME))

    def release_water(self):
        if self.released == self.conditions.initial_water:
            return
        axis = self.mouth.xmat.reshape(3, 3)[:, 2]
        remaining_fraction = (self.conditions.initial_water - self.released) / WATER_COUNT
        # A fuller bottle reaches its mouth at a smaller tilt. Flow scales with sqrt(head).
        head = max(0., .21 * remaining_fraction - .12 - axis[2])
        scale = (self.conditions.flow_before if self.steps * CONTROL_DT < self.conditions.switch_time
                 else self.conditions.flow_after)
        self.flow_credit += 43 * scale * sqrt(head) * CONTROL_DT
        while self.flow_credit >= 1. and self.released < self.conditions.initial_water:
            index = self.released
            self.flow_credit -= 1.
            self.released += 1
            mujoco.mj_objectVelocity(
                self.model, self.data, mujoco.mjtObj.mjOBJ_SITE, self.mouth.id, self.mouth_velocity, 0,
            )
            # Separate parcels emitted during the same controller tick.
            spacing = .005 + .007 * int(self.flow_credit)
            self.data.qpos[self.drop_joints[index]] = self.mouth.xpos + spacing * axis
            self.data.qvel[self.drop_dofs[index]] = self.mouth_velocity[3:] + .16 * sqrt(head) * axis
            self.data.qacc_warmstart[self.drop_dofs[index]] = 0.
            self.model.geom_contype[self.drop_geoms[index]] = WATER_BIT
            self.model.geom_conaffinity[self.drop_geoms[index]] = WATER_BIT

    def water_counts(self):
        water = self.data.xpos[self.drop_bodies[:self.released]]
        cup = (water - self.mug.xpos) @ self.mug.xmat.reshape(3, 3)
        in_cup = ((cup[:, :2]**2).sum(axis=1) < MUG_RADIUS**2) & (cup[:, 2] >= MUG_FLOOR) & (cup[:, 2] < MUG_RIM)
        caught = int(in_cup.sum())
        return caught, self.conditions.initial_water - self.released, self.released - caught

    def result(self):
        mujoco.mj_kinematics(self.model, self.data)
        caught, remaining, spilled = self.water_counts()
        runtime = TABLE_SETTLE_STEPS * self.model.opt.timestep + self.steps * CONTROL_DT
        unstable = (
            np.any(self.data.warning.number)
            or not np.isfinite(self.data.qpos).all()
            or abs(self.data.time - runtime) > CONTROL_DT / 2
        )
        return Result(caught, remaining, spilled, self.started_on_table, self.picked_up,
                      self.lift_height, self.grasp_offset, bool(self.dropped), bool(unstable),
                      self.conditions.target, bool(self.bottle.xmat[8] > .9))

    def run(self, parameters, start, *, tilt=True, grip=True, conditions=None):
        self.reset(start, conditions)
        while not self.done:
            self.step(parameters, tilt=tilt, grip=grip)
        return self.result()
