"""Passive dial and measurement of each physics step."""

from contextlib import contextmanager
from dataclasses import dataclass, field
from math import degrees, pi, sin
from pathlib import Path

import mujoco
import numpy as np

from shadow_controller import FINGER_JOINTS, RETRACT_END, ShadowHandController


NOTCH_COUNT = 12
CLICK = 2 * pi / NOTCH_COUNT
DETENT_PEAK_TORQUE = 0.019  # N m
ANGLE_TOLERANCE = 0.1  # degrees
SETTLE_SPEED = 0.2  # degrees per second
CONTACT_THRESHOLD = 0.001  # newtons
SETTLE_WINDOW = 0.30  # seconds
DIAL_CONTACT_BIT = 2  # fingertips' bit 1 still allows hand self-contact
TRIAL_TIME = RETRACT_END + 1.55


@dataclass
class Measurements:
    start_notch: int
    contact_enabled: bool
    angle: float = field(init=False)
    minimum: float = field(init=False)
    peak: float = field(init=False)
    max_drift: float = 0.0
    max_settle_error: float = 0.0
    max_settle_speed: float = 0.0
    fingers: set[str] = field(default_factory=set)
    loaded_pegs: set[int] = field(default_factory=set)
    last_contact_angle: float | None = None
    contacted_after_release: bool = False
    contact_pair_seen: bool = False
    unexpected_contact: bool = False
    external_force_seen: bool = False
    physics_warning: bool = False

    def __post_init__(self):
        self.angle = self.minimum = self.peak = self.start_angle

    @property
    def start_angle(self):
        return degrees(self.start_notch * CLICK)

    @property
    def target_angle(self):
        return degrees((self.start_notch + self.contact_enabled) * CLICK)

    @property
    def overshot(self):
        return self.peak > self.target_angle + ANGLE_TOLERANCE


class ClickTrial:
    def __init__(self, start_notch=0, contact_enabled=True):
        self.model = mujoco.MjModel.from_xml_path(str(Path(__file__).with_name("scene.xml")))
        self.data = mujoco.MjData(self.model)
        hinge = self.model.joint("dial_hinge")
        self.hinge_position = int(hinge.qposadr[0])
        self.hinge_velocity = int(hinge.dofadr[0])
        self.fingertips = {self.model.geom(f"{name}_tip").id: name for name in FINGER_JOINTS}
        self.pegs = {self.model.geom(f"peg_{i:02d}").id: i for i in range(NOTCH_COUNT)}
        self.dial_geoms = set(np.flatnonzero(self.model.geom_bodyid == self.model.body("dial").id))
        self.contact_force = np.zeros(6)
        self.dt = self.model.opt.timestep
        self.total_steps = round(TRIAL_TIME / self.dt)
        self.controller = ShadowHandController(self.model, self.data)
        self.settling_step = self.total_steps - round(SETTLE_WINDOW / self.dt) + 1
        self.reset(start_notch, contact_enabled)

    def reset(self, start_notch, contact_enabled):
        if start_notch not in range(NOTCH_COUNT):
            raise ValueError(f"Start notch must be between 0 and {NOTCH_COUNT - 1}")
        for tip in self.fingertips:
            self.model.geom_contype[tip] &= ~DIAL_CONTACT_BIT
            if contact_enabled:
                self.model.geom_contype[tip] |= DIAL_CONTACT_BIT
        mujoco.mj_resetData(self.model, self.data)
        self.measurements = Measurements(start_notch, contact_enabled)
        self.steps = 0
        self.data.qpos[self.hinge_position] = start_notch * CLICK
        self.controller.reset(self.data)
        mujoco.mj_forward(self.model, self.data)

    @contextmanager
    def detents(self):
        previous = mujoco.get_mjcb_passive()

        def passive_force(model, data):
            if previous is not None:
                previous(model, data)
            if model is self.model:
                # Negative gradient of (peak torque / N) * (1 - cos(N * angle)).
                angle = data.qpos[self.hinge_position]
                data.qfrc_passive[self.hinge_velocity] -= DETENT_PEAK_TORQUE * sin(NOTCH_COUNT * angle)

        mujoco.set_mjcb_passive(passive_force)
        try:
            yield
        finally:
            mujoco.set_mjcb_passive(previous)

    @property
    def done(self):
        return self.steps >= self.total_steps

    def step(self):
        self.controller.command(self.data, self.steps)
        contact_angle = degrees(self.data.qpos[self.hinge_position])
        mujoco.mj_step(self.model, self.data)
        self.steps += 1

        result = self.measurements
        if np.any(self.data.warning.number) or abs(self.data.time - self.steps * self.dt) > self.dt / 2:
            result.physics_warning = True
        result.angle = degrees(self.data.qpos[self.hinge_position])
        result.minimum = min(result.minimum, result.angle)
        result.peak = max(result.peak, result.angle)
        result.max_drift = max(result.max_drift, abs(result.angle - result.start_angle))
        if self.steps >= self.settling_step:
            speed = abs(degrees(self.data.qvel[self.hinge_velocity]))
            result.max_settle_speed = max(result.max_settle_speed, speed)
            error = abs(result.angle - result.target_angle)
            result.max_settle_error = max(result.max_settle_error, error)
        if self.data.qfrc_applied[self.hinge_velocity] or np.any(self.data.xfrc_applied):
            result.external_force_seen = True

        # MuJoCo's contact forces refer to the state used to integrate this step.
        for i in range(self.data.ncon):
            geom1, geom2 = self.data.contact[i].geom
            if geom1 in self.dial_geoms:
                geom1, geom2 = geom2, geom1
            if geom2 in self.dial_geoms:
                expected_pair = geom1 in self.fingertips and geom2 in self.pegs
                result.contact_pair_seen |= expected_pair
                mujoco.mj_contactForce(self.model, self.data, i, self.contact_force)
                if self.contact_force[0] > CONTACT_THRESHOLD:
                    if not expected_pair:
                        result.unexpected_contact = True
                        continue
                    result.fingers.add(self.fingertips[geom1])
                    result.loaded_pegs.add(self.pegs[geom2])
                    result.last_contact_angle = contact_angle
                    result.contacted_after_release |= self.steps > self.controller.retract_step
