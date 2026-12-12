"""Two-finger hand, scripted click, and measurement of each physics step."""

from contextlib import contextmanager
from dataclasses import dataclass, field
from math import acos, atan2, cos, degrees, hypot, pi, sin
from pathlib import Path

import mujoco
import numpy as np


NOTCH_COUNT = 12
CLICK = 2 * pi / NOTCH_COUNT
DETENT_PEAK_TORQUE = 0.019  # N m
ANGLE_TOLERANCE = 0.1  # degrees
SETTLE_SPEED = 0.2  # degrees per second
CONTACT_THRESHOLD = 0.001  # newtons
SETTLE_WINDOW = 0.30  # seconds

PEG_RADIUS = 0.078  # distance from dial center
PARK_RADIUS = 0.130
START_AZIMUTH = -CLICK / 2  # approach in the gap between pegs
END_AZIMUTH = 0.125
MIDDLE_PARK = (0.113, 0.086)
APPROACH_TIME = 0.45
PUSH_TIME = 0.95
RELEASE_TIME = 0.35
RELEASE_END = APPROACH_TIME + PUSH_TIME + RELEASE_TIME
TRIAL_TIME = RELEASE_END + 1.45

FINGERS = {
    "index": ("index_base", "index_knuckle"),
    "middle": ("middle_base", "middle_knuckle"),
}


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
    last_contact_angle: float | None = None
    contacted_after_release: bool = False
    contact_pair_seen: bool = False
    external_force_seen: bool = False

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


def smoothstep(fraction):
    x = min(max(fraction, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def index_path(time):
    """Approach behind a peg, sweep counterclockwise, and retract radially."""
    if time < APPROACH_TIME:
        blend = smoothstep(time / APPROACH_TIME)
        radius = PARK_RADIUS + blend * (PEG_RADIUS - PARK_RADIUS)
        azimuth = START_AZIMUTH
    elif time < APPROACH_TIME + PUSH_TIME:
        blend = smoothstep((time - APPROACH_TIME) / PUSH_TIME)
        radius = PEG_RADIUS
        azimuth = START_AZIMUTH + blend * (END_AZIMUTH - START_AZIMUTH)
    else:
        blend = smoothstep((time - APPROACH_TIME - PUSH_TIME) / RELEASE_TIME)
        radius = PEG_RADIUS + blend * (PARK_RADIUS - PEG_RADIUS)
        azimuth = END_AZIMUTH
    return radius * cos(azimuth), radius * sin(azimuth)


class ClickTrial:
    def __init__(self, start_notch=0, contact_enabled=True):
        self.model = mujoco.MjModel.from_xml_path(str(Path(__file__).with_name("scene.xml")))
        self.data = mujoco.MjData(self.model)
        self.hinge = self.model.joint("dial_hinge")
        self.hinge_position = int(self.hinge.qposadr[0])
        self.hinge_velocity = int(self.hinge.dofadr[0])
        self.fingertips = {self.model.geom(f"{name}_tip").id: name for name in FINGERS}
        self.pegs = {self.model.geom(f"peg_{i:02d}").id for i in range(NOTCH_COUNT)}
        self.contact_force = np.zeros(6)
        self.dt = self.model.opt.timestep
        self.total_steps = round(TRIAL_TIME / self.dt)
        self.release_step = round(RELEASE_END / self.dt)
        self.settling_step = self.total_steps - round(SETTLE_WINDOW / self.dt) + 1
        self.reset(start_notch, contact_enabled)

    def reset(self, start_notch, contact_enabled):
        if start_notch not in range(NOTCH_COUNT):
            raise ValueError(f"Start notch must be between 0 and {NOTCH_COUNT - 1}")
        for tip in self.fingertips:
            self.model.geom_contype[tip] = int(contact_enabled)
        mujoco.mj_resetData(self.model, self.data)
        self.measurements = Measurements(start_notch, contact_enabled)
        self.steps = 0
        self.data.qpos[self.hinge_position] = start_notch * CLICK
        self.command_fingers(0.0)
        for joints in FINGERS.values():
            for name in joints:
                position = self.model.joint(name).qposadr[0]
                self.data.qpos[position] = self.data.actuator(f"{name}_position").ctrl[0]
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

    def command_fingers(self, time):
        self.place_finger("index", index_path(time), elbow_sign=-1)
        self.place_finger("middle", MIDDLE_PARK, elbow_sign=1)

    def place_finger(self, finger, target, elbow_sign):
        base = self.model.body(finger)
        # Both finger bases sit on the fixed palm, which faces along world -x.
        wrist = self.model.body("wrist").pos
        x = wrist[0] - base.pos[0] - target[0]
        y = wrist[1] - base.pos[1] - target[1]
        link = self.model.body(f"{finger}_distal").pos[0]
        pad = self.model.geom(f"{finger}_tip").pos[0]
        elbow_cos = (hypot(x, y) ** 2 - link**2 - pad**2) / (2 * link * pad)
        elbow = elbow_sign * acos(elbow_cos)
        shoulder = atan2(y, x) - atan2(pad * sin(elbow), link + pad * cos(elbow))
        for name, angle in zip(FINGERS[finger], (shoulder, elbow)):
            self.data.actuator(f"{name}_position").ctrl[0] = angle

    @property
    def done(self):
        return self.steps >= self.total_steps

    def step(self):
        self.command_fingers(self.steps * self.dt)
        contact_angle = degrees(self.data.qpos[self.hinge_position])
        mujoco.mj_step(self.model, self.data)
        self.steps += 1

        result = self.measurements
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
            if geom1 in self.pegs:
                geom1, geom2 = geom2, geom1
            if geom1 in self.fingertips and geom2 in self.pegs:
                result.contact_pair_seen = True
                mujoco.mj_contactForce(self.model, self.data, i, self.contact_force)
                if self.contact_force[0] > CONTACT_THRESHOLD:
                    result.fingers.add(self.fingertips[geom1])
                    result.last_contact_angle = contact_angle
                    result.contacted_after_release |= self.steps > self.release_step
