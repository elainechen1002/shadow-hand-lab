"""Schedule lateral hand movement and reuse the finger contact controller."""

from dataclasses import replace

import numpy as np

from .judge import FLICK_DISTANCE, HIT_WINDOW
from .model import FINGERS, SLIDE_POSITIONS
from .play import MAX_ROUTING_LOOKAHEAD, MOBILE_ROUTING_LOOKAHEAD, REST, FingerPolicy


MOBILE_MOTION = {
    "shift_lead_s": .156,
    "settle_tolerance_m": .0032,
    "settle_speed_mps": .115,
    "shift_lift_rad": .040,
    "hold_transfer_s": 0.,
    "hold_route_lookahead_s": MOBILE_ROUTING_LOOKAHEAD,
    "protect_hold_approach_s": 0.,
    "flick_transfer_s": 0.,
    "outer_flick_abduction_gain": 0.,
    "outer_toward_inset_rad": 0.,
}
MOBILE_SWITCHES = {
    "shift_after_tap": False, "recover_late_tap": False,
    "spread_outer_chords": False, "spread_center_chords": False,
    "spread_outer_holds": False,
}
SPREAD_LANES = (0, 1, 3, 4)
SPREAD_POSES = {
    SPREAD_LANES: (-.14, -.094, -.094, -.14),
    (0, 1, 2, 4): (-.14, -.094, .12, -.14),
    (0, 2, 3, 4): (-.14, .12, -.094, -.14),
}


def reachable_lanes(target):
    # Fingers are ordered index to little; the scene's lane indices follow the same direction.
    bank = int(target < 0.)
    return tuple(range(bank, bank + len(FINGERS)))


class MobilePolicy:
    def __init__(self, weights, *, move=True):
        self.fingers = FingerPolicy(weights)
        self.move = move
        self.motion = MOBILE_MOTION.copy()
        self.switches = MOBILE_SWITCHES.copy()
        self.last_shift = -np.inf
        self.spread_lanes = SPREAD_LANES

    def configure_flicks(self, motion):
        self.fingers.configure_flicks({name: value for name, value in motion.items()
                                       if name not in MOBILE_MOTION and name not in MOBILE_SWITCHES})
        for name in MOBILE_MOTION.keys() & motion.keys():
            value = motion[name]
            if not np.isfinite(value) or value < 0.:
                raise ValueError(f"{name} must be finite and nonnegative.")
            if name == "hold_route_lookahead_s" and value > MAX_ROUTING_LOOKAHEAD:
                raise ValueError("Hold routing lookahead exceeds the chart preview.")
            self.motion[name] = value
        for name in MOBILE_SWITCHES.keys() & motion.keys():
            if type(motion[name]) is not bool:
                raise ValueError(f"{name} must be boolean.")
            self.switches[name] = motion[name]
        return self

    def lifting(self, target):
        poses = np.tile(REST, (len(FINGERS), 1))
        poses[:, 1] = self.motion["shift_lift_rad"]
        if target == 0.:
            poses[:, 0] = SPREAD_POSES[self.spread_lanes]
        return np.append(poses.ravel(), target)

    def tapped(self, observation, note, lanes):
        if note.kind != "tap" or note.lane not in lanes:
            return False
        finger = lanes.index(note.lane)
        if observation.contact_lane[finger] != note.lane:
            return False
        onset = observation.contact_start[finger]
        if abs(onset - note.time) > HIT_WINDOW:
            return False
        nearest = min((n for n in observation.preview[note.lane] if n.time >= self.last_shift),
                      key=lambda n: abs(onset - n.time), default=None)
        return note == nearest

    def busy(self, observation, lanes, next_edge):
        for finger, lane in enumerate(lanes):
            for note in observation.preview[lane]:
                age = observation.time - note.time
                if note.time < self.last_shift or note.time >= next_edge.time - HIT_WINDOW or age < -.028:
                    continue
                if note.kind == "tap":
                    if self.switches["shift_after_tap"] and self.tapped(observation, note, lanes):
                        continue
                    until = max(.038, self.fingers.tap_dwell) if self.switches["recover_late_tap"] else self.fingers.tap_dwell
                    if age <= until:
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

    def next_target(self, observation, edge):
        opposite = observation.preview[-1 if edge.lane == 0 else 0]
        outer_chord = self.switches["spread_outer_chords"] and edge.kind == "tap" and any(
            note.kind == "tap" and note.time == edge.time for note in opposite
        )
        overlap = None
        preview = observation.preview
        cutoff = observation.time + MOBILE_ROUTING_LOOKAHEAD
        if self.switches["spread_outer_holds"]:
            transfer = self.motion["hold_transfer_s"]
            if transfer and observation.routing_preview is not None:
                preview = observation.routing_preview
                cutoff = observation.time + self.motion["hold_route_lookahead_s"]
            across = preview[-1 if edge.lane == 0 else 0]
            overlap = next((note for note in across if (edge.kind == "hold" or note.kind == "hold")
                            and note.time <= cutoff
                            and max(note.time, edge.time) - min(note.end, edge.end) <= transfer), None)
        flick_pair = None
        if self.motion["flick_transfer_s"]:
            flick_pair = next((note for note in opposite if (note.kind == "flick" or edge.kind == "flick")
                              and abs(note.time - edge.time) <= self.motion["flick_transfer_s"]), None)
        if outer_chord or overlap is not None or flick_pair is not None:
            if self.switches["spread_center_chords"]:
                start, end = edge.time, edge.end
                for partner in (overlap, flick_pair):
                    if partner is not None:
                        start, end = min(start, partner.time), max(end, partner.end)
                end = min(end, cutoff)
                required = {lane for lane, pending in enumerate(preview)
                            if any(start <= note.time <= end or
                                   (flick_pair is not None and note.kind == "hold" and note.time <= end and note.end >= start)
                                   for note in pending)}
                for candidate in (self.spread_lanes, *SPREAD_POSES):
                    if required.issubset(candidate):
                        return 0., candidate
            return 0., SPREAD_LANES
        return SLIDE_POSITIONS[int(edge.lane != 0)], self.spread_lanes

    def next_move(self, observation, target, lanes):
        earliest = max(self.last_shift, observation.time - .018)
        edge = min((note for notes in (observation.preview[0], observation.preview[-1]) for note in notes
                    if note.time >= earliest
                    and not (self.switches["shift_after_tap"] and self.tapped(observation, note, lanes))), default=None)
        if target == 0.:
            missing = next(lane for lane in range(len(observation.preview)) if lane not in lanes)
            pending = next((note for note in observation.preview[missing] if note.time >= earliest), None)
            if pending is not None and (edge is None or pending.time < edge.time):
                side = SLIDE_POSITIONS[int(edge is not None and edge.lane != 0)]
                return pending, side, self.spread_lanes
        requested, spread = self.next_target(observation, edge) if edge is not None else (target, self.spread_lanes)
        return edge, requested, spread

    def action(self, observation):
        if observation.time == 0.:
            self.last_shift = -np.inf
            self.spread_lanes = SPREAD_LANES
        target = observation.slide_target
        lanes = self.spread_lanes if target == 0. else reachable_lanes(target)
        if (abs(observation.slide_x - target) > self.motion["settle_tolerance_m"]
                or abs(observation.slide_rate) > self.motion["settle_speed_mps"]):
            return self.lifting(target)
        if (target == 0. and self.spread_lanes != SPREAD_LANES and observation.time < self.last_shift + .065
                and np.max(np.abs(observation.position[:, 0] - SPREAD_POSES[self.spread_lanes])) > .055):
            return self.lifting(target)
        if self.move:
            note, requested, spread = self.next_move(observation, target, lanes)
            if (note is not None and (requested != target or spread != self.spread_lanes)
                    and note.time - observation.time <= self.motion["shift_lead_s"]
                    and not self.busy(observation, lanes, note)
                    and not (self.motion["protect_hold_approach_s"] and note.kind == "hold" and note.lane in lanes
                             and note.time - observation.time < self.motion["protect_hold_approach_s"])):
                if max(observation.contacts) < 0:
                    self.last_shift = observation.time
                    target = requested
                    self.spread_lanes = spread
                return self.lifting(target)

        def remap(note, finger):
            time = note.time
            if (self.switches["recover_late_tap"] and note.kind == "tap"
                    and self.fingers.tap_dwell < observation.time - time <= .038
                    and not self.tapped(observation, note, lanes)):
                time += .016
            return replace(note, lane=finger, time=time)

        notes = tuple(tuple(remap(note, finger) for note in observation.preview[lane] if note.time >= self.last_shift)
                      for finger, lane in enumerate(lanes))
        prior = (observation.prior_notes[lane] for lane in lanes)
        preceding = tuple(replace(note, lane=finger) if note is not None and note.time >= self.last_shift else None
                          for finger, note in enumerate(prior))
        contacts = tuple(-1 if lane < 0 else lanes.index(lane) if lane in lanes else len(FINGERS)
                         for lane in observation.contacts)
        released_lane = observation.released_lane
        if released_lane is not None and self.fingers.retract_after_flick_contact:
            released_lane = np.asarray([lanes.index(lane) if lane in lanes else -1 for lane in released_lane])
        fingers = replace(observation, preview=notes, prior_notes=preceding, contacts=contacts,
                          contact_lane=np.asarray([lanes.index(lane) if lane in lanes else -1
                                                   for lane in observation.contact_lane]),
                          released_lane=released_lane)
        commands = self.fingers.action(fingers)
        if target == 0.:
            commands[::3] = SPREAD_POSES[self.spread_lanes]
        gain = self.motion["outer_flick_abduction_gain"]
        inset = self.motion["outer_toward_inset_rad"]
        if gain or inset:
            for finger in (0, len(FINGERS) - 1):
                lane = lanes[finger]
                if lane not in (0, len(observation.preview) - 1):
                    continue
                flick = next((note for note in observation.preview[lane] if note.kind == "flick" and note.direction == 1
                              and -.080 <= observation.time - note.time <= .148), None)
                if flick is None:
                    continue
                abduction = 3 * finger
                commands[abduction] += inset
                if gain and observation.contacts[finger] == lane and abs(observation.contact_start[finger] - flick.time) <= HIT_WINDOW:
                    target_angle = commands[abduction]
                    outward_deflection = target_angle - observation.position[finger, 0]
                    commands[abduction] += np.clip(gain * outward_deflection, 0., .18)
        return np.append(commands, target)
