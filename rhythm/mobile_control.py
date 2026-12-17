"""Schedule lateral hand movement and reuse the finger contact controller."""

from dataclasses import replace

import numpy as np

from .judge import FLICK_DISTANCE, HIT_WINDOW
from .model import FINGERS, SLIDE_POSITIONS
from .play import REST, FingerPolicy


MOBILE_MOTION = {
    "shift_lead_s": .156,
    "settle_tolerance_m": .0032,
    "settle_speed_mps": .115,
    "shift_lift_rad": .040,
}


class MobilePolicy:
    def __init__(self, weights, *, move=True):
        self.fingers = FingerPolicy(weights)
        self.move = move
        self.motion = MOBILE_MOTION.copy()
        self.last_shift = -np.inf

    def configure_flicks(self, motion):
        self.fingers.configure_flicks({name: value for name, value in motion.items() if name not in MOBILE_MOTION})
        for name in MOBILE_MOTION.keys() & motion.keys():
            value = motion[name]
            if not np.isfinite(value) or value < 0.:
                raise ValueError(f"{name} must be finite and nonnegative.")
            self.motion[name] = value
        return self

    def lifting(self, target):
        pose = REST.copy()
        pose[1] = self.motion["shift_lift_rad"]
        return np.append(np.tile(pose, len(FINGERS)), target)

    def busy(self, observation, bank, next_edge):
        for finger, notes in enumerate(observation.preview[bank:bank + len(FINGERS)]):
            for note in notes:
                age = observation.time - note.time
                if note.time < self.last_shift or note.time >= next_edge.time - HIT_WINDOW or age < -.028:
                    continue
                if note.kind == "tap" and age <= self.fingers.tap_dwell:
                    return True
                if note.kind == "hold" and observation.time < note.end:
                    return True
                if note.kind == "flick" and age <= .144:
                    start = observation.contact_start[finger]
                    bound = observation.contact_y_bounds[finger, int(note.direction == 1)]
                    travel = note.direction * (bound - observation.contact_start_y[finger])
                    if (observation.contact_lane[finger] != note.lane or abs(start - note.time) > HIT_WINDOW
                            or travel < FLICK_DISTANCE):
                        return True
        return False

    def action(self, observation):
        if observation.time == 0.:
            self.last_shift = -np.inf
        bank = int(observation.slide_target < 0.)
        target = SLIDE_POSITIONS[bank]
        if (abs(observation.slide_x - target) > self.motion["settle_tolerance_m"]
                or abs(observation.slide_rate) > self.motion["settle_speed_mps"]):
            return self.lifting(target)
        if self.move:
            edge = min((note for notes in (observation.preview[0], observation.preview[-1]) for note in notes
                        if note.time >= max(self.last_shift, observation.time - .018)), default=None)
            if (edge is not None and int(edge.lane != 0) != bank
                    and edge.time - observation.time <= self.motion["shift_lead_s"]
                    and not self.busy(observation, bank, edge)):
                if max(observation.contacts) < 0:
                    self.last_shift = observation.time
                    target = SLIDE_POSITIONS[1 - bank]
                return self.lifting(target)

        notes = tuple(tuple(replace(note, lane=finger) for note in pending if note.time >= self.last_shift)
                      for finger, pending in enumerate(observation.preview[bank:bank + len(FINGERS)]))
        preceding = tuple(replace(note, lane=finger) if note is not None and note.time >= self.last_shift else None
                          for finger, note in enumerate(observation.prior_notes[bank:bank + len(FINGERS)]))
        contacts = tuple(-1 if lane < 0 else lane - bank if lane >= bank else len(FINGERS)
                         for lane in observation.contacts)
        fingers = replace(observation, preview=notes, prior_notes=preceding, contacts=contacts,
                          contact_lane=observation.contact_lane - bank)
        return np.append(self.fingers.action(fingers), target)
