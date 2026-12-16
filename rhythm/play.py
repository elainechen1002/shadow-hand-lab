"""MuJoCo environment and observation-driven finger control."""

from dataclasses import dataclass

import mujoco
import numpy as np

from .judge import Judge
from .model import DT, FINGERS, LANE_WIDTH, PANEL_BIT, WRIST_JOINT, make_model


CONTROL_INTERVAL = .004
LOOKAHEAD = .20
CONTACT_FORCE = .010
REST = np.array((0., .22, .28))
FLAT = np.array((0., .46, .46))
AWAY_END = np.array((0., .51, .34))
CURL = np.array((0., .43, 1.40))
PREP = np.array((0., .04, 1.71))
HOLD_FLEXION_OFFSET = .085
WRIST_FLEXION_COMPENSATION = 1.5
PARAMETERS = (
    "tap_lead", "hold_lead", "toward_lead", "away_lead", "tap_dwell",
    "joint_feedback", "velocity_feedback", "contact_feedback",
    "toward_sweep", "away_sweep",
)
SCRIPT_WEIGHTS = np.array((-.48, -.48, -.50, -.96, 0., 0., 0., 0., 0., 0.))


@dataclass
class Observation:
    time: float
    position: np.ndarray
    velocity: np.ndarray
    contacts: tuple[int, ...]
    preview: tuple[tuple, ...]
    wrist_pitch: float


class FingerPolicy:
    """Finger control with feedback from the passive wrist."""

    def __init__(self, weights):
        w = np.asarray(weights, dtype=float)
        if w.shape != (len(PARAMETERS),) or not np.all(np.isfinite(w)) or np.any(abs(w) > 1):
            raise ValueError("Policy weights must be finite and in [-1, 1].")
        self.tap_lead, self.hold_lead, self.toward_lead, self.away_lead = .031 + .025*w[:4]
        self.tap_dwell = .033 + .017*w[4]
        self.joint_feedback, self.velocity_feedback, self.contact_feedback = w[5:8]
        self.toward_sweep, self.away_sweep = .046 + .015*w[8:]

    def action(self, observation):
        commands = np.tile(REST, (4, 1))
        for lane, notes in enumerate(observation.preview):
            prep = False
            for note in notes:
                age = observation.time - note.time
                lead = self.tap_lead
                end = self.tap_dwell
                if note.kind == "hold":
                    lead, end = self.hold_lead, note.duration + .014
                elif note.kind == "flick":
                    lead = self.toward_lead if note.direction == 1 else self.away_lead
                    end = .143
                lead += .013 * self.joint_feedback * (observation.position[lane, 1] - REST[1])
                lead += .0015 * self.velocity_feedback * np.clip(observation.velocity[lane, 1], -6, 6)
                contact = observation.contacts[lane] >= 0
                if -lead <= age <= end:
                    command = FLAT
                    if note.kind == "flick":
                        first, last = (FLAT, CURL) if note.direction == 1 else (CURL, AWAY_END)
                        sweep_time = self.toward_sweep if note.direction == 1 else self.away_sweep
                        blend = min(max((age + lead - .045) / sweep_time, 0.), 1.)
                        command = first + blend * (last - first)
                    commands[lane] = command
                    if note.kind == "hold":
                        commands[lane, 1] += HOLD_FLEXION_OFFSET
                    commands[lane, 1] += .028 * self.contact_feedback * (1 if contact else -1)
                    break
                if note.kind == "flick" and note.direction == -1 and -.155 <= age < -lead:
                    prep = True
            else:
                if prep:
                    commands[lane] = PREP
        # Tilt moves the palm and fingers together. Proximal flexion offsets
        # most of that shared motion while each finger follows its own note.
        commands[:, 1] -= WRIST_FLEXION_COMPENSATION * observation.wrist_pitch
        return commands.ravel()


class Game:
    def __init__(self):
        self.model = make_model()
        self.data = mujoco.MjData(self.model)
        wrist = self.model.joint(WRIST_JOINT)
        self.wrist_qpos = int(wrist.qposadr[0])
        self.finger_qpos = slice(self.wrist_qpos + 1, None)
        self.finger_qvel = slice(int(wrist.dofadr[0]) + 1, None)
        self.panel = self.model.geom("touchscreen").id
        self.tips = {self.model.geom(f"{finger}_tip").id: i for i, finger in enumerate(FINGERS)}
        self.pads = [self.model.site(f"{finger}_pad").id for finger in FINGERS]
        self.force = np.zeros(6)
        self.control_steps = round(CONTROL_INTERVAL / DT)

    def reset(self, chart, *, contact=True):
        self.model.geom_conaffinity[self.panel] = PANEL_BIT if contact else 0
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.finger_qpos] = np.tile((0., REST[1], REST[2]/2, REST[2]/2), 4)
        self.data.ctrl[:] = np.tile(REST, 4)
        mujoco.mj_forward(self.model, self.data)
        self.chart = chart
        self.judge = Judge(chart)
        self.steps = 0
        self.lanes = (-1,) * 4
        self.notes = tuple(tuple(note for note in chart.notes if note.lane == lane) for lane in range(4))
        self.cursors = [0] * 4
        self.wrist_min = self.wrist_max = self.wrist_pitch

    @property
    def done(self):
        return self.data.time >= self.chart.end - DT / 2

    @property
    def time(self):
        return self.data.time

    @property
    def wrist_pitch(self):
        return float(self.data.qpos[self.wrist_qpos])

    def observe(self):
        preview = []
        time = self.data.time
        for lane, notes in enumerate(self.notes):
            index = self.cursors[lane]
            while index < len(notes) and notes[index].end + .16 < time:
                index += 1
            self.cursors[lane] = index
            visible = []
            for note in notes[index:index+3]:
                if note.time > time + LOOKAHEAD:
                    break
                visible.append(note)
            preview.append(tuple(visible))
        return Observation(time, self.data.qpos[self.finger_qpos].reshape(4, 4),
                           self.data.qvel[self.finger_qvel].reshape(4, 4), self.lanes,
                           tuple(preview), self.wrist_pitch)

    def contacts(self):
        lanes = [-1] * 4
        best = [0.] * 4
        model, data = self.model, self.data
        for n in range(data.ncon):
            contact = data.contact[n]
            a, b = contact.geom
            if b == self.panel:
                a, b = b, a
            if a != self.panel or b not in self.tips or contact.efc_address < 0:
                continue
            finger = self.tips[b]
            mujoco.mj_contactForce(model, data, n, self.force)
            force = float(self.force[0])
            loaded = force >= CONTACT_FORCE
            continuing = self.lanes[finger] >= 0 and contact.dist <= 0
            if (loaded or continuing) and (lanes[finger] < 0 or force > best[finger]):
                # Lanes run left to right on the paddle from the index tip.
                lane = int((2 * LANE_WIDTH - contact.pos[0]) / LANE_WIDTH)
                lanes[finger] = max(0, min(lane, 3))
                best[finger] = force
        return tuple(lanes)

    def step(self, controller):
        if self.steps % self.control_steps == 0:
            self.data.ctrl[:] = controller.action(self.observe())
        sample_time = self.data.time
        mujoco.mj_step(self.model, self.data)
        self.steps += 1
        if self.data.time <= sample_time:
            raise RuntimeError("MuJoCo reset simulation time during the replay.")
        pitch = self.wrist_pitch
        self.wrist_min = min(self.wrist_min, pitch)
        self.wrist_max = max(self.wrist_max, pitch)
        self.lanes = self.contacts()
        # Contact geometry and sites are from the state used to integrate this step.
        self.judge.sample(sample_time, self.lanes, self.data.site_xpos[self.pads, 1])

    def run(self, chart, controller, *, contact=True):
        self.reset(chart, contact=contact)
        while not self.done:
            self.step(controller)
        return self.judge
