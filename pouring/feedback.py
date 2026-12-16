"""Adaptive pouring with a delayed, noisy scale under the mug."""

from collections import deque
from dataclasses import dataclass, replace
from math import atan2
from pathlib import Path

import mujoco
import numpy as np

from .task import CONTROL_DT, TILT_START, TILT_TIME, Conditions, smoothstep


FEEDBACK_HORIZON = 16.
RETURN_TIME = .46
WEIGH_TIME = .98
TRIM_RAMP = .60
TARGETS = (12, 24, 36)
FEEDBACK_POLICY = Path(__file__).with_name("feedback_policy.json")
PAIRED_FLOWS = {"flow speeds up": 1.36, "flow slows down": .65}


def paired_conditions(flow_after):
    return Conditions(target=24, initial_water=45, flow_before=1., flow_after=flow_after, switch_time=4.04,
                      sensor_delay=3, sensor_noise=.22, sensor_seed=815)


@dataclass(frozen=True)
class Meter:
    bulk_pitch: float = 1.94
    bulk_lead: float = .69
    reserve: float = 5.
    trim_lead: float = .56
    trim_offset: float = 0.


def adaptive_motion(previous):
    motion = list(previous)
    # Clearance keeps the bottle and fingers away from the load cell during recovery.
    motion[1], motion[2], motion[4] = -.004, .026, .15
    return motion


class MugScale:
    """Tare table contact forces and reject short impacts before differentiating."""

    def __init__(self, task):
        self.task = task
        gravity = -task.model.opt.gravity[2]
        self.tare = task.model.body_subtreemass[task.mug.id] * gravity
        self.parcel_weight = task.model.body_mass[task.drop_bodies[0]] * gravity
        self.delay = task.conditions.sensor_delay
        self.noise = task.conditions.sensor_noise
        self.rng = np.random.default_rng(task.conditions.sensor_seed)
        self.samples = deque([0.] * (self.delay + 5), maxlen=self.delay + 5)
        self.history = deque([0.] * 11, maxlen=11)
        self.fill = 0.
        self.rate = 0.
        self.clear_ticks = 10

    @property
    def ready(self):
        return self.clear_ticks >= 5 + self.delay

    def read(self):
        task = self.task
        force = 0.
        touched = False
        for index, contact in enumerate(task.data.contact[:task.data.ncon]):
            if contact.efc_address < 0:
                continue
            a, b = contact.geom
            if ((a == task.table and b in task.mug_geoms) or
                    (b == task.table and a in task.mug_geoms)):
                mujoco.mj_contactForce(task.model, task.data, index, task.contact_force)
                force += task.contact_force[0]
            elif a in task.mug_geoms:
                touched |= b in task.hand_geoms or b in task.bottle_shell
            elif b in task.mug_geoms:
                touched |= a in task.hand_geoms or a in task.bottle_shell
        if touched:
            self.clear_ticks = 0
            self.samples = deque([self.fill] * (self.delay + 5), maxlen=self.delay + 5)
            self.history = deque([self.fill] * 11, maxlen=11)
            self.rate = 0.
            return self.fill, self.rate
        self.clear_ticks += 1
        self.samples.append((force - self.tare) / self.parcel_weight + self.rng.normal(0., self.noise))
        median = float(np.median(tuple(self.samples)[:5]))
        self.fill = max(0., self.fill + np.clip(.42 * (median - self.fill), -.85, 1.05))
        self.history.append(self.fill)
        self.rate = float(np.clip((self.fill - self.history[0]) / (CONTROL_DT * (len(self.history) - 1)), 0., 48.))
        return self.fill, self.rate


class FeedbackPour:
    """A fast pour, a settling window, and measured finishing pulses."""

    def __init__(self, meter, target):
        self.meter = meter
        self.target = target
        self.phase = "bulk"
        self.phase_start = TILT_START
        self.commanded_pitch = 0.
        self.return_start = None
        self.return_pitch = 0.
        self.trim_angle = 0.
        self.trim_start_pitch = 0.
        self.trim_fill = 0.
        self.n_trims = 0

    def begin_return(self, time):
        self.phase = "weigh"
        self.phase_start = time
        self.return_pitch = self.commanded_pitch
        if self.return_start is None:
            self.return_start = time
        return self.commanded_pitch

    def begin_trim(self, time, fill, wrist_angle, bottle_angle):
        self.phase = "trim"
        self.phase_start = time
        self.trim_fill = fill
        self.trim_start_pitch = self.commanded_pitch
        grasp_angle = max(-.15, min(.48, bottle_angle - wrist_angle))
        deficit = self.target - fill
        close_to_target = .045 * max(0., min(1., (8. - deficit) / 5.))
        self.trim_angle = 1.505 + .0046 * self.target + self.meter.trim_offset - grasp_angle - close_to_target
        self.n_trims += 1

    def command(self, time, fill, rate, wrist_angle, bottle_angle, scale_ready):
        if time < TILT_START:
            return 0.
        if self.phase == "finished":
            return self.commanded_pitch
        elapsed = time - self.phase_start
        if self.phase == "bulk":
            if self.target <= TARGETS[0]:
                self.begin_trim(time, fill, wrist_angle, bottle_angle)
                return 0.
            bulk_limit = .87 + .014 * (self.target - 24)
            if (scale_ready and fill > .55 and fill + self.meter.bulk_lead * rate >= self.target - self.meter.reserve
                    or elapsed >= bulk_limit):
                return self.begin_return(time)
            self.commanded_pitch = self.meter.bulk_pitch * smoothstep(elapsed / TILT_TIME)
        elif self.phase == "weigh":
            upright_pitch = min(.12, max(-.56, wrist_angle - bottle_angle))
            blend = smoothstep(elapsed / RETURN_TIME)
            self.commanded_pitch = self.return_pitch + blend * (upright_pitch - self.return_pitch)
            if elapsed >= WEIGH_TIME and scale_ready and abs(bottle_angle) <= .27:
                if round(fill) >= self.target - 2 or self.n_trims >= 4:
                    self.phase = "finished"
                else:
                    self.begin_trim(time, fill, wrist_angle, bottle_angle)
        else:
            if (scale_ready and fill >= self.trim_fill + .45
                    and fill + self.meter.trim_lead * rate >= self.target - 1.35
                    or elapsed >= 2.65):
                return self.begin_return(time)
            creep = max(0., elapsed - TRIM_RAMP - .28) * .078
            target = min(2.05, self.trim_angle + creep)
            self.commanded_pitch = self.trim_start_pitch + (target - self.trim_start_pitch) * smoothstep(elapsed / TRIM_RAMP)
        return self.commanded_pitch


class FeedbackTrial:
    """Advance the same controller in the viewer and the headless benchmark."""

    def __init__(self, task, motion, meter, start, conditions, *, replay=None):
        task.reset(start, replace(conditions, refine_grasp=True), horizon=FEEDBACK_HORIZON)
        self.task = task
        self.motion = motion
        self.controller = FeedbackPour(meter, conditions.target)
        self.scale = MugScale(task)
        self.replay = replay

    @property
    def done(self):
        return self.task.done or self.controller.phase == "finished" or self.task.dropped

    def step(self, *, trace=None, tilt=True, grip=True):
        task = self.task
        time = task.steps * CONTROL_DT
        if time < TILT_START - .12:
            reading = (0., 0.)
        else:
            reading = self.scale.read()
            if self.replay is not None:
                reading = self.replay[min(task.steps, len(self.replay) - 1)]
        wrist = float(task.data.qpos[task.rig_joints[3]])
        bottle = atan2(-task.bottle.xmat[2], task.bottle.xmat[8])
        pitch = self.controller.command(time, *reading, wrist, bottle, self.scale.ready)
        if trace is not None:
            trace.append((time, *reading, task.water_counts()[0], wrist, pitch, self.controller.phase))
        task.step(self.motion, pitch_command=pitch, tilt=tilt, grip=grip)


def rollout(task, motion, meter, start, conditions, *, replay=None, trace=None):
    trial = FeedbackTrial(task, motion, meter, start, conditions, replay=replay)
    while not trial.done:
        trial.step(trace=trace)
    return task.result()
