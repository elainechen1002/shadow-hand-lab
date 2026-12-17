"""Guide a slow away flick along the panel using the observed fingertip."""

import mujoco
import numpy as np

from rhythm.judge import FLICK_DISTANCE, HIT_WINDOW
from rhythm.model import DIGITS


def away_contact(observation, finger, notes, lane=None):
    lane = finger if lane is None else lane
    if observation.contacts[finger] != lane or observation.contact_lane[finger] != lane:
        return None
    start = observation.contact_start[finger]
    if not any(note.kind == "flick" and note.direction == -1 and abs(start - note.time) <= HIT_WINDOW
               for note in notes):
        return None
    return observation.time - start, observation.contact_start_y[finger] - observation.contact_y_bounds[finger, 0]


def progress_deficit(elapsed, progress, slack=0.):
    expected = FLICK_DISTANCE * np.clip((elapsed - .024) / .110, 0., 1.)
    return max(0., expected - progress - slack)


class TangentFeedback:
    def __init__(self, policy, game, gain):
        self.policy = policy
        self.game = game
        self.gain = gain
        self.jacobian = np.zeros((3, game.model.nv))
        self.dofs = [[int(game.model.joint(f"rh_{digit}J{joint}").dofadr[0]) for joint in (3, 2, 1)]
                     for digit in DIGITS]
        self.ctrl_range = game.model.actuator_ctrlrange[:12].reshape(4, 3, 2)

    def action(self, observation):
        targets = np.asarray(self.policy.action(observation)).ravel()
        command = targets[:12].reshape(4, 3)
        for finger, lane in enumerate(observation.contacts):
            if lane < 0 or (not self.game.mobile and lane != finger) or command[finger, 1] < .30:
                continue
            state = away_contact(observation, finger, observation.preview[lane], lane)
            if state is None:
                continue
            elapsed, traveled = state
            if not .035 <= elapsed <= .130:
                continue
            error = progress_deficit(elapsed, traveled, slack=.00030)
            if error == 0.:
                continue
            mujoco.mj_jacSite(self.game.model, self.game.data, self.jacobian, None, self.game.pads[finger])
            prox, middle, distal = self.dofs[finger]
            # A unit of tendon travel is treated as half a radian at each distal joint.
            gradient = self.jacobian[:, [prox, middle]]
            gradient[:, 1] = .5 * (gradient[:, 1] + self.jacobian[:, distal])
            normal = gradient[2]
            along = -gradient[1]
            tangent = along - normal * (along @ normal) / (normal @ normal + 1e-10)
            delta = self.gain * error * tangent / (tangent @ tangent + .00004)
            delta /= max(1., float(max(abs(delta[0]) / .055, abs(delta[1]) / .16)))
            limits = self.ctrl_range[finger, 1:]
            command[finger, 1:] = np.clip(command[finger, 1:] + delta, limits[:, 0], limits[:, 1])
        return targets
