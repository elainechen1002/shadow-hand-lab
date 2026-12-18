"""MuJoCo environment and observation-driven finger control."""

from dataclasses import dataclass

import mujoco
import numpy as np

from .experiments.parallel_feedback import ParallelFlickControl
from .judge import FLICK_DISTANCE, FLICK_WINDOW, HIT_WINDOW, Judge
from .model import (DT, FINGERS, LANE_WIDTH, MOBILE_LANE_COUNT, PANEL_BIT, SLIDE_ACTUATOR,
                    SLIDE_JOINT, SLIDE_POSITIONS, WRIST_JOINT, make_model)


CONTROL_INTERVAL = .004
LOOKAHEAD = .20
MOBILE_LOOKAHEAD = .28
MOBILE_ROUTING_LOOKAHEAD = .65
MAX_ROUTING_LOOKAHEAD = .90
CONTACT_FORCE = .010
EARLY_SLIDE_SAMPLE = .020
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
    wrist_rate: float
    contact_start: np.ndarray
    contact_lane: np.ndarray
    contact_start_y: np.ndarray
    contact_y_bounds: np.ndarray
    prior_notes: tuple = (None,) * 4
    flick_travel_time: np.ndarray | None = None
    early_slide_y: np.ndarray | None = None
    slide_x: float = 0.
    slide_rate: float = 0.
    slide_target: float = 0.
    routing_preview: tuple | None = None
    released_lane: np.ndarray | None = None
    released_onset: np.ndarray | None = None
    pad_z: np.ndarray | None = None
    contact_low_z: np.ndarray | None = None
    normal_force: np.ndarray | None = None
    clearance_error_m: float = 0.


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
        self.toward_sweep_weight = float(w[8])
        self.away_start = CURL
        self.away_hold_start = None
        self.away_prep = PREP
        self.away_prep_recovery = 0.
        self.away_end = AWAY_END
        self.toward_end = CURL
        self.away_wait = .045
        self.toward_wait = .045
        self.slow_away_threshold = .0016
        self.slow_away_advance = 0.
        self.away_late_extension = 0.
        self.away_late_unload = 0.
        self.away_force_limit = 30.
        self.away_force_gain = 0.
        self.repeat_away_wait = None
        self.repeat_toward_pressure = 0.
        self.toward_contact_pressure = 0.
        self.toward_loaded_feedback_scale = 1.
        self.toward_force_target = 10.
        self.toward_force_gain = 0.
        self.toward_rise_gain = 0.
        self.clearance_gain = 0.
        self.lower_clearance_scale = 1.
        self.repeat_lift_lead = 0.
        self.repeat_switch_time = .043
        self.tap_late_flexion = 0.
        self.yielded_flick = np.full(4, -np.inf)
        self.repeat_lifting = np.zeros(4, dtype=bool)
        self.last_action_time = -np.inf
        self.away_release = .143
        self.away_delay = 0.
        self.away_wrist_lead_reduction = 0.
        self.away_wrist_pitch_threshold = .017
        self.away_approach_reduction = [{} for _ in FINGERS]
        self.toward_delay = 0.
        self.hold_flexion = HOLD_FLEXION_OFFSET
        self.hold_wrist_gain = 0.
        self.hold_velocity_gain = 0.
        self.hold_flick_preload = 0.
        self.hold_preload_away_only = False
        self.hold_preload_end = .160
        self.opposed_stagger = 0.
        self.opposed_toward_pressure = 0.
        self.opposed_toward_wrist_gain = 0.
        self.opposed_toward_velocity_gain = 0.
        self.opposed_support_window = CONTROL_INTERVAL
        self.early_toward_delay = 0.
        self.two_hold_toward_delay = 0.
        self.flick_release_distance = None
        self.flick_retract = None
        self.flick_retract_delay = 0.
        self.flick_retract_during_two_holds = True
        self.retract_after_flick_contact = False
        self.parallel_toward_stagger = 0.
        self.parallel_away_stagger = 0.
        self.parallel_toward_wrist_gain = 0.
        self.parallel_away_requires_hold = False
        self.parallel_control = None

    def configure_flicks(self, motion):
        tendons = {
            "away_start_tendon_rad": ("away_start", CURL),
            "away_hold_start_tendon_rad": ("away_hold_start", CURL),
            "away_prep_tendon_rad": ("away_prep", PREP),
            "away_end_tendon_rad": ("away_end", AWAY_END),
            "toward_end_tendon_rad": ("toward_end", CURL),
        }
        nonnegative = {"away_wait_s": "away_wait", "toward_wait_s": "toward_wait", "away_release_s": "away_release",
                   "repeat_away_wait_s": "repeat_away_wait",
                   "slow_away_advance_s": "slow_away_advance",
                   "opposed_support_window_s": "opposed_support_window",
                   "early_toward_delay_s": "early_toward_delay",
                   "two_hold_toward_delay_s": "two_hold_toward_delay",
                   "flick_retract_delay_s": "flick_retract_delay",
                   "hold_preload_end_s": "hold_preload_end",
                   "toward_force_target_n": "toward_force_target",
                   "toward_force_gain_rad_per_n": "toward_force_gain",
                   "toward_rise_gain_rad_per_m": "toward_rise_gain",
                   "away_late_extension_rad": "away_late_extension",
                   "away_late_unload_rad": "away_late_unload",
                   "away_force_limit_n": "away_force_limit",
                   "away_force_gain_rad_per_n": "away_force_gain",
                   "away_wrist_lead_reduction_s": "away_wrist_lead_reduction",
                   "away_wrist_pitch_threshold_rad": "away_wrist_pitch_threshold",
                   "clearance_gain_rad_per_m": "clearance_gain",
                   "repeat_lift_lead_s": "repeat_lift_lead",
                   "repeat_switch_time_s": "repeat_switch_time",
                   "tap_late_flexion_rad": "tap_late_flexion"}
        adjustments = {
            "hold_flexion_rad": "hold_flexion",
            "hold_wrist_gain": "hold_wrist_gain",
            "hold_velocity_gain_s": "hold_velocity_gain",
            "hold_flick_preload_rad": "hold_flick_preload",
            "away_delay_s": "away_delay",
            "toward_delay_s": "toward_delay",
            "opposed_stagger_s": "opposed_stagger",
            "opposed_toward_pressure_rad": "opposed_toward_pressure",
            "opposed_toward_wrist_gain": "opposed_toward_wrist_gain",
            "opposed_toward_velocity_gain_s": "opposed_toward_velocity_gain",
            "repeat_toward_pressure_rad": "repeat_toward_pressure",
            "toward_contact_pressure_rad": "toward_contact_pressure",
            "parallel_toward_stagger_s": "parallel_toward_stagger",
            "parallel_away_stagger_s": "parallel_away_stagger",
            "parallel_toward_wrist_gain": "parallel_toward_wrist_gain",
        }
        switches = {"hold_preload_away_only": "hold_preload_away_only",
                    "flick_retract_during_two_holds": "flick_retract_during_two_holds",
                    "retract_after_flick_contact": "retract_after_flick_contact",
                    "parallel_away_requires_hold": "parallel_away_requires_hold"}
        allowed = ({"toward_min_s", "toward_range_s", "toward_end_flexion_rad",
                    "flick_release_m", "flick_retract_rad",
                    "slow_away_threshold_m", "away_prep_flexion_rad", "away_prep_recovery_rad",
                    "toward_loaded_feedback_scale", "lower_clearance_scale"}
                   | switches.keys() | tendons.keys() | nonnegative.keys() | adjustments.keys())
        if motion.keys() - allowed:
            raise ValueError(f"Unknown motion settings: {motion}")
        if "toward_range_s" in motion:
            lower, upper = motion["toward_range_s"]
            if not 0 < lower <= upper or not np.isfinite(upper):
                raise ValueError("Toward sweep range must be positive, finite, and ordered.")
            self.toward_sweep = lower + (upper - lower) * (self.toward_sweep_weight + 1) / 2
        if "toward_min_s" in motion:
            minimum = motion["toward_min_s"]
            if not np.isfinite(minimum) or minimum <= 0:
                raise ValueError("Toward sweep minimum must be positive and finite.")
            self.toward_sweep = max(self.toward_sweep, minimum)
        for key, (attribute, default) in tendons.items():
            if key in motion:
                value = motion[key]
                if not 0 <= value <= np.pi:
                    raise ValueError(f"{key} is outside the tendon control range.")
                pose = default.copy()
                pose[2] = value
                setattr(self, attribute, pose)
        if "away_prep_flexion_rad" in motion:
            value = motion["away_prep_flexion_rad"]
            if not -.25 <= value <= REST[1]:
                raise ValueError("Away preparation flexion must be within the extension range.")
            self.away_prep = self.away_prep.copy()
            self.away_prep[1] = value
        if "toward_end_flexion_rad" in motion:
            value = motion["toward_end_flexion_rad"]
            if not -.25 <= value <= np.pi / 2:
                raise ValueError("Toward sweep flexion must stay within the proximal joint range.")
            self.toward_end = self.toward_end.copy()
            self.toward_end[1] = value
        if "away_prep_recovery_rad" in motion:
            value = motion["away_prep_recovery_rad"]
            if not 0. <= value <= .25 + self.away_prep[1]:
                raise ValueError("Away preparation recovery must stay within the extension range.")
            self.away_prep_recovery = value
        if "toward_loaded_feedback_scale" in motion:
            value = motion["toward_loaded_feedback_scale"]
            if not 0. <= value <= 1.:
                raise ValueError("Loaded toward feedback scale must be between zero and one.")
            self.toward_loaded_feedback_scale = value
        if "lower_clearance_scale" in motion:
            value = motion["lower_clearance_scale"]
            if not 0. <= value <= 1.:
                raise ValueError("Lower clearance scale must be between zero and one.")
            self.lower_clearance_scale = value
        for key, attribute in nonnegative.items():
            if key in motion:
                value = motion[key]
                if not np.isfinite(value) or value < 0:
                    raise ValueError(f"{key} must be finite and nonnegative.")
                setattr(self, attribute, value)
        for key, attribute in adjustments.items():
            if key in motion:
                value = motion[key]
                if not np.isfinite(value):
                    raise ValueError(f"{key} must be finite.")
                setattr(self, attribute, value)
        if "flick_release_m" in motion:
            value = motion["flick_release_m"]
            if not np.isfinite(value) or value < FLICK_DISTANCE:
                raise ValueError("Release travel must meet the physical flick distance.")
            self.flick_release_distance = value
        if "flick_retract_rad" in motion:
            value = motion["flick_retract_rad"]
            if not -.25 <= value <= REST[1]:
                raise ValueError("Flick retraction must be within the extension range.")
            self.flick_retract = value
        if "slow_away_threshold_m" in motion:
            value = motion["slow_away_threshold_m"]
            if not 0. <= value <= FLICK_DISTANCE:
                raise ValueError("The early slide threshold must be within the physical flick distance.")
            self.slow_away_threshold = value
        for key, attribute in switches.items():
            if key in motion:
                if type(motion[key]) is not bool:
                    raise ValueError(f"{key} must be boolean.")
                setattr(self, attribute, motion[key])
        if self.parallel_toward_wrist_gain < 0.:
            raise ValueError("Parallel toward wrist gain must be nonnegative.")
        if any((self.parallel_toward_stagger, self.parallel_away_stagger, self.parallel_toward_wrist_gain)):
            self.parallel_control = ParallelFlickControl(self.finger_action, self.parallel_toward_stagger,
                                                        self.parallel_away_stagger, self.parallel_toward_wrist_gain,
                                                        self.parallel_away_requires_hold)
        else:
            self.parallel_control = None
        return self

    def flick_travel_complete(self, observation, note):
        lane = note.lane
        if self.flick_release_distance is None or observation.contact_lane[lane] != lane:
            return False
        if abs(observation.contact_start[lane] - note.time) > HIT_WINDOW + 1e-9:
            return False
        endpoint = observation.contact_y_bounds[lane, int(note.direction == 1)]
        return note.direction * (endpoint - observation.contact_start_y[lane]) >= self.flick_release_distance

    @staticmethod
    def other_holds(observation, lane, time):
        return sum(any(note.kind == "hold" and note.time <= time <= note.end for note in notes)
                   for other, notes in enumerate(observation.preview) if other != lane)

    def action(self, observation):
        if self.repeat_lift_lead or self.away_wrist_lead_reduction:
            if observation.time <= self.last_action_time:
                self.yielded_flick.fill(-np.inf)
                self.repeat_lifting.fill(False)
                for approach in self.away_approach_reduction:
                    approach.clear()
            self.last_action_time = observation.time
        if self.parallel_control is not None:
            return self.parallel_control.action(observation)
        return self.finger_action(observation)

    def give_repeat_time(self, observation, lane, note, following):
        if following is None or following.kind != "flick" or following.time - observation.time > self.repeat_lift_lead:
            return False
        onset = observation.contact_start[lane]
        if observation.contacts[lane] != lane or abs(onset - note.time) > HIT_WINDOW:
            return True
        # Use the smaller of the remaining flick window and the time available
        # before lifting or re-pressing would leave the next note too late.
        deadline = min(onset + FLICK_WINDOW, following.time + HIT_WINDOW - self.repeat_switch_time)
        if deadline <= observation.time:
            return True
        start = observation.contact_start_y[lane]
        bound = observation.contact_y_bounds[lane, int(note.direction == 1)]
        travel = note.direction * (bound - start)
        early = (note.direction * (observation.early_slide_y[lane] - start)
                 if observation.early_slide_y is not None else np.nan)
        velocity = ((travel - early) / max(.004, observation.time - onset - EARLY_SLIDE_SAMPLE)
                    if np.isfinite(early) else travel / max(.004, observation.time - onset))
        return travel + max(0., velocity) * (deadline - observation.time) < FLICK_DISTANCE

    def finger_action(self, observation):
        commands = np.tile(REST, (4, 1))
        clearance = observation.clearance_error_m
        if clearance < 0.:
            clearance *= self.lower_clearance_scale
        clearance_flexion = max(-.045, min(.045, self.clearance_gain * clearance))
        opposed_control = any((self.opposed_stagger, self.opposed_toward_pressure,
                               self.opposed_toward_wrist_gain, self.opposed_toward_velocity_gain,
                               self.away_delay, self.toward_delay, self.early_toward_delay, self.two_hold_toward_delay))
        for lane, notes in enumerate(observation.preview):
            prep = None
            if self.repeat_lifting[lane]:
                if observation.contacts[lane] >= 0:
                    commands[lane, 1] = REST[1] if self.flick_retract is None else self.flick_retract
                    continue
                self.repeat_lifting[lane] = False
            for index, (previous, note) in enumerate(zip((observation.prior_notes[lane], *notes), notes)):
                if note.kind == "flick" and note.time <= self.yielded_flick[lane]:
                    continue
                age = observation.time - note.time
                lead = self.tap_lead
                end = self.tap_dwell
                opposed = False
                separation = np.inf
                backup_tap = (self.tap_late_flexion and note.kind == "tap" and observation.wrist_pitch < -.025
                              and observation.contacts[lane] < 0
                              and (observation.contact_lane[lane] != lane
                                   or abs(observation.contact_start[lane] - note.time) > HIT_WINDOW))
                if backup_tap:
                    end = max(end, .038)
                if note.kind == "hold":
                    lead, end = self.hold_lead, note.duration + .014
                elif note.kind == "flick":
                    if opposed_control:
                        separation = min((other.time - note.time for other_lane, pending in enumerate(observation.preview)
                                          if other_lane != lane for other in pending
                                          if other.kind == "flick" and other.direction == -note.direction),
                                         key=abs, default=np.inf)
                    opposed = abs(separation) <= CONTROL_INTERVAL
                    if opposed:
                        age += note.direction * self.opposed_stagger
                    else:
                        age -= self.toward_delay if note.direction == 1 else self.away_delay
                    if note.direction == 1 and abs(separation) <= self.opposed_support_window:
                        if separation > CONTROL_INTERVAL:
                            age -= min(separation, self.early_toward_delay)
                        if self.two_hold_toward_delay and self.other_holds(observation, lane, note.time) >= 2:
                            age -= self.two_hold_toward_delay
                    lead = self.toward_lead if note.direction == 1 else self.away_lead
                    if (note.direction == -1 and self.away_wrist_lead_reduction
                            and observation.time >= note.time - .026):
                        # Choose the approach before contact so the resulting wrist
                        # movement cannot change the same fingertip's start time.
                        approach = self.away_approach_reduction[lane]
                        if note.time not in approach:
                            approach[note.time] = (
                                self.away_wrist_lead_reduction
                                if observation.wrist_pitch < -self.away_wrist_pitch_threshold else 0.
                            )
                        lead -= approach[note.time]
                    end = .143 if note.direction == 1 else self.away_release
                lead += .013 * self.joint_feedback * (observation.position[lane, 1] - REST[1])
                lead += .0015 * self.velocity_feedback * np.clip(observation.velocity[lane, 1], -6, 6)
                contact = observation.contacts[lane] >= 0
                if -lead <= age <= end:
                    command = FLAT
                    if note.kind == "flick":
                        if (self.retract_after_flick_contact and observation.released_lane is not None
                                and observation.released_lane[lane] == lane):
                            onset = observation.released_onset[lane]
                            nearest = min(notes, key=lambda pending: abs(pending.time - onset))
                            if nearest == note and abs(onset - note.time) <= HIT_WINDOW:
                                commands[lane, 1] = REST[1] if self.flick_retract is None else self.flick_retract
                                continue
                        if self.flick_travel_complete(observation, note):
                            if self.flick_retract is not None and observation.contacts[lane] == lane:
                                reached = (observation.flick_travel_time[lane, int(note.direction == 1)]
                                           if observation.flick_travel_time is not None else observation.time)
                                hold_clear = (self.flick_retract_during_two_holds
                                              or self.other_holds(observation, lane, observation.time) < 2)
                                if hold_clear and observation.time >= reached + self.flick_retract_delay:
                                    commands[lane, 1] = self.flick_retract
                                    break
                            continue
                        if self.repeat_lift_lead and index + 1 < len(notes) and self.give_repeat_time(
                            observation, lane, note, notes[index + 1]
                        ):
                            self.yielded_flick[lane] = note.time
                            self.repeat_lifting[lane] = observation.contacts[lane] >= 0
                            commands[lane, 1] = REST[1] if self.flick_retract is None else self.flick_retract
                            break
                        first, last = (FLAT, self.toward_end) if note.direction == 1 else (self.away_start, self.away_end)
                        held_away = (note.direction == -1 and self.away_hold_start is not None
                                     and self.other_holds(observation, lane, note.time))
                        if held_away:
                            first = self.away_hold_start
                        sweep_time = self.toward_sweep if note.direction == 1 else self.away_sweep
                        wait = self.toward_wait if note.direction == 1 else self.away_wait
                        quick_reversal = (previous is not None and previous.kind == "flick"
                                          and previous.direction != note.direction
                                          and note.time - previous.time <= .210)
                        if quick_reversal and note.direction == -1 and self.repeat_away_wait is not None:
                            wait = self.repeat_away_wait
                        if (note.direction == -1 and not held_away and self.slow_away_advance
                                and observation.early_slide_y is not None
                                and observation.contacts[lane] == lane and observation.contact_lane[lane] == lane
                                and abs(observation.contact_start[lane] - note.time) <= HIT_WINDOW):
                            early_travel = observation.contact_start_y[lane] - observation.early_slide_y[lane]
                            if early_travel < self.slow_away_threshold:
                                wait = max(0., wait - self.slow_away_advance)
                        blend = min(max((age + lead - wait) / sweep_time, 0.), 1.)
                        command = first + blend * (last - first)
                        if (note.direction == -1 and (self.away_late_extension or self.away_late_unload or self.away_force_gain)
                                and observation.contacts[lane] == lane and observation.contact_lane[lane] == lane
                                and abs(observation.contact_start[lane] - note.time) <= HIT_WINDOW):
                            elapsed = observation.time - observation.contact_start[lane]
                            if self.away_force_gain and observation.normal_force is not None and elapsed >= .032:
                                excess = max(0., observation.normal_force[lane] - self.away_force_limit)
                                ramp = min(1., (elapsed - .032) / .024)
                                command[1] -= ramp * min(.18, self.away_force_gain * excess)
                            if elapsed >= .066:
                                travel = observation.contact_start_y[lane] - observation.contact_y_bounds[lane, 0]
                                target = FLICK_DISTANCE * min(1., (elapsed - .022) / .108)
                                correction = max(0., min(1., (target - travel) / .002))
                                command[1] -= correction * self.away_late_unload
                                command[2] = max(0., command[2] - correction * self.away_late_extension)
                        if (note.direction == 1 and observation.contacts[lane] == lane
                                and abs(observation.contact_start[lane] - note.time) <= HIT_WINDOW):
                            if quick_reversal:
                                command[1] += self.repeat_toward_pressure
                            elapsed = observation.time - observation.contact_start[lane]
                            if self.toward_contact_pressure:
                                command[1] += self.toward_contact_pressure * np.clip((elapsed - .012) / .024, 0., 1.)
                            if elapsed >= .016:
                                support = 0.
                                if self.toward_force_gain and observation.normal_force is not None:
                                    support += self.toward_force_gain * max(0., self.toward_force_target - observation.normal_force[lane])
                                if self.toward_rise_gain and observation.contact_low_z is not None:
                                    rise = observation.pad_z[lane] - observation.contact_low_z[lane]
                                    support += self.toward_rise_gain * max(0., rise - .0012)
                                command[1] += min(.11, support)
                    commands[lane] = command
                    if note.kind == "flick" and note.direction == 1 and abs(separation) <= self.opposed_support_window:
                        commands[lane, 1] += self.opposed_toward_pressure
                        commands[lane, 1] += max(0., -self.opposed_toward_wrist_gain * observation.wrist_pitch)
                        commands[lane, 1] += min(.10, max(
                            0., -self.opposed_toward_velocity_gain * observation.wrist_rate
                        ))
                    if note.kind == "hold":
                        commands[lane, 1] += self.hold_flexion
                        commands[lane, 1] += max(0., -self.hold_wrist_gain * observation.wrist_pitch)
                        commands[lane, 1] += min(.10, max(0., -self.hold_velocity_gain * observation.wrist_rate))
                        if self.hold_flick_preload:
                            preload = max((
                                min(1., max(0., (observation.time - other.time + .055) / .022),
                                    max(0., (self.hold_preload_end + other.time - observation.time) / .026))
                                for other_lane, pending in enumerate(observation.preview) if other_lane != lane
                                for other in pending if other.kind == "flick"
                                and (not self.hold_preload_away_only or other.direction == -1)
                            ), default=0.)
                            commands[lane, 1] += self.hold_flick_preload * preload
                    feedback = self.contact_feedback
                    if note.kind == "flick" and note.direction == 1 and contact:
                        feedback *= self.toward_loaded_feedback_scale
                    commands[lane, 1] += .028 * feedback * (1 if contact else -1)
                    commands[lane, 1] += clearance_flexion
                    if backup_tap:
                        commands[lane, 1] += self.tap_late_flexion * max(0., min(1., (age - .006) / .014))
                    break
                if note.kind == "flick" and note.direction == -1 and -.155 <= age < -lead:
                    prep = note
            else:
                if prep is not None:
                    commands[lane] = self.away_prep
                    if self.away_prep_recovery and observation.contact_lane[lane] == lane:
                        # The last onset remains observable after lifting. Keep the tip
                        # clear until the timed press instead of returning to the same pose.
                        early = prep.time - observation.contact_start[lane]
                        if HIT_WINDOW < early <= .17:
                            commands[lane, 1] -= self.away_prep_recovery
        # Tilt moves the palm and fingers together. Proximal flexion offsets
        # most of that shared motion while each finger follows its own note.
        commands[:, 1] -= WRIST_FLEXION_COMPENSATION * observation.wrist_pitch
        return commands.ravel()


class Game:
    def __init__(self, lane_count=4):
        self.lane_count = lane_count
        self.mobile = lane_count == MOBILE_LANE_COUNT
        self.model = make_model(lane_count)
        self.data = mujoco.MjData(self.model)
        wrist = self.model.joint(WRIST_JOINT)
        self.wrist_qpos = int(wrist.qposadr[0])
        self.wrist_dof = int(wrist.dofadr[0])
        self.finger_qpos = slice(self.wrist_qpos + 1, None)
        self.finger_qvel = slice(self.wrist_dof + 1, None)
        if self.mobile:
            slide = self.model.joint(SLIDE_JOINT)
            self.slide_qpos = int(slide.qposadr[0])
            self.slide_dof = int(slide.dofadr[0])
            self.slide_actuator = self.model.actuator(SLIDE_ACTUATOR).id
        self.panel = self.model.geom("touchscreen").id
        self.tips = {self.model.geom(f"{finger}_tip").id: i for i, finger in enumerate(FINGERS)}
        self.pads = [self.model.site(f"{finger}_pad").id for finger in FINGERS]
        self.force = np.zeros(6)
        self.control_steps = round(CONTROL_INTERVAL / DT)
        self.place_at_rest()
        self.nominal_pad_height = float(np.mean(self.data.site_xpos[self.pads, 2]))

    def place_at_rest(self):
        self.data.qpos[self.finger_qpos] = np.tile((0., REST[1], REST[2]/2, REST[2]/2), 4)
        self.data.ctrl[:12] = np.tile(REST, 4)
        if self.mobile:
            self.data.qpos[self.slide_qpos] = self.data.ctrl[self.slide_actuator] = SLIDE_POSITIONS[0]
            self.slide_min = self.slide_max = SLIDE_POSITIONS[0]
        mujoco.mj_forward(self.model, self.data)

    def reset(self, chart, *, contact=True):
        if chart.lane_count != self.lane_count:
            raise ValueError("Chart and touchscreen must have the same number of lanes.")
        self.model.geom_conaffinity[self.panel] = PANEL_BIT if contact else 0
        mujoco.mj_resetData(self.model, self.data)
        self.place_at_rest()
        self.clearance_error_m = float(np.mean(self.data.site_xpos[self.pads, 2])) - self.nominal_pad_height
        self.chart = chart
        self.judge = Judge(chart)
        self.steps = 0
        self.lanes = (-1,) * 4
        self.contact_start = np.full(4, -np.inf)
        self.contact_lane = np.full(4, -1)
        self.released_lane = np.full(4, -1)
        self.released_onset = np.full(4, -np.inf)
        self.contact_low_z = np.full(4, np.inf)
        self.normal_force = np.zeros(4)
        self.contact_start_y = np.zeros(4)
        self.contact_y_bounds = np.zeros((4, 2))
        self.flick_travel_time = np.full((4, 2), np.inf)
        self.early_slide_y = np.full(4, np.nan)
        self.notes = tuple(tuple(note for note in chart.notes if note.lane == lane) for lane in range(self.lane_count))
        self.cursors = [0] * self.lane_count
        self.wrist_min = self.wrist_max = self.wrist_pitch

    @property
    def done(self):
        return self.data.time >= self.chart.end - self.model.opt.timestep / 2

    @property
    def time(self):
        return self.data.time

    @property
    def wrist_pitch(self):
        return float(self.data.qpos[self.wrist_qpos])

    def observe(self):
        preview = []
        routing = [] if self.mobile else None
        prior = []
        time = self.data.time
        lookahead = MOBILE_LOOKAHEAD if self.mobile else LOOKAHEAD
        for lane, notes in enumerate(self.notes):
            index = self.cursors[lane]
            while index < len(notes) and notes[index].end + .16 < time:
                index += 1
            self.cursors[lane] = index
            prior.append(notes[index - 1] if index else None)
            visible = []
            for note in notes[index:index+3]:
                if note.time > time + lookahead:
                    break
                visible.append(note)
            preview.append(tuple(visible))
            if routing is not None:
                routing.append(tuple(note for note in notes[index:index+8]
                                     if note.time <= time + MAX_ROUTING_LOOKAHEAD))
        return Observation(time, self.data.qpos[self.finger_qpos].reshape(4, 4),
                           self.data.qvel[self.finger_qvel].reshape(4, 4), self.lanes,
                           tuple(preview), self.wrist_pitch, float(self.data.qvel[self.wrist_dof]),
                           self.contact_start, self.contact_lane, self.contact_start_y, self.contact_y_bounds,
                           tuple(prior), self.flick_travel_time, self.early_slide_y,
                           float(self.data.qpos[self.slide_qpos]) if self.mobile else 0.,
                           float(self.data.qvel[self.slide_dof]) if self.mobile else 0.,
                           float(self.data.ctrl[self.slide_actuator]) if self.mobile else 0.,
                           tuple(routing) if routing is not None else None,
                           self.released_lane, self.released_onset,
                           self.data.site_xpos[self.pads, 2], self.contact_low_z, self.normal_force,
                           self.clearance_error_m)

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
                lane = int((self.lane_count / 2 * LANE_WIDTH - contact.pos[0]) / LANE_WIDTH)
                lanes[finger] = max(0, min(lane, self.lane_count - 1))
                best[finger] = force
        self.normal_force[:] = best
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
        if self.mobile:
            position = float(self.data.qpos[self.slide_qpos])
            self.slide_min = min(self.slide_min, position)
            self.slide_max = max(self.slide_max, position)
        previous, self.lanes = self.lanes, self.contacts()
        # Contact geometry and sites are from the state used to integrate this step.
        pads = self.data.site_xpos[self.pads]
        for finger, lane in enumerate(self.lanes):
            if previous[finger] >= 0 and lane != previous[finger]:
                self.released_lane[finger] = self.contact_lane[finger]
                self.released_onset[finger] = self.contact_start[finger]
            if lane < 0:
                continue
            y, z = pads[finger, 1:]
            if previous[finger] < 0:
                self.contact_start[finger] = sample_time
                self.contact_lane[finger] = lane
                self.contact_start_y[finger] = y
                self.contact_y_bounds[finger] = y
                self.flick_travel_time[finger] = np.inf
                self.early_slide_y[finger] = np.nan
                self.contact_low_z[finger] = z
            elif lane == self.contact_lane[finger]:
                self.contact_low_z[finger] = min(self.contact_low_z[finger], z)
                lower, upper = self.contact_y_bounds[finger]
                self.contact_y_bounds[finger] = min(lower, y), max(upper, y)
                travel = y - self.contact_start_y[finger]
                if abs(travel) >= FLICK_DISTANCE:
                    column = int(travel >= 0.)
                    self.flick_travel_time[finger, column] = min(self.flick_travel_time[finger, column], sample_time)
                if np.isnan(self.early_slide_y[finger]) and sample_time >= self.contact_start[finger] + EARLY_SLIDE_SAMPLE - 1e-9:
                    self.early_slide_y[finger] = y
        self.judge.sample(sample_time, self.lanes, pads[:, 1])

    def run(self, chart, controller, *, contact=True):
        self.reset(chart, contact=contact)
        while not self.done:
            self.step(controller)
        return self.judge
