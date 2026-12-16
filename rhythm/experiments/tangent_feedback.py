"""Guide a slow away flick along the panel using the observed fingertip."""

import mujoco
import numpy as np

from rhythm.judge import FLICK_DISTANCE, HIT_WINDOW
from rhythm.model import DIGITS


def away_contact(observation, lane, notes):
    if observation.contacts[lane] != lane or observation.contact_lane[lane] != lane:
        return None
    start = observation.contact_start[lane]
    if not any(note.kind == "flick" and note.direction == -1 and abs(start - note.time) <= HIT_WINDOW
               for note in notes):
        return None
    return observation.time - start, observation.contact_start_y[lane] - observation.contact_y_bounds[lane, 0]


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
        self.ctrl_range = game.model.actuator_ctrlrange.reshape(4, 3, 2)

    def action(self, observation):
        command = self.policy.action(observation).reshape(4, 3)
        for lane, notes in enumerate(observation.preview):
            if command[lane, 1] < .30:
                continue
            state = away_contact(observation, lane, notes)
            if state is None:
                continue
            elapsed, traveled = state
            if not .035 <= elapsed <= .130:
                continue
            error = progress_deficit(elapsed, traveled, slack=.00030)
            if error == 0.:
                continue
            mujoco.mj_jacSite(self.game.model, self.game.data, self.jacobian, None, self.game.pads[lane])
            prox, middle, distal = self.dofs[lane]
            # A unit of tendon travel is treated as half a radian at each distal joint.
            gradient = self.jacobian[:, [prox, middle]]
            gradient[:, 1] = .5 * (gradient[:, 1] + self.jacobian[:, distal])
            normal = gradient[2]
            along = -gradient[1]
            tangent = along - normal * (along @ normal) / (normal @ normal + 1e-10)
            delta = self.gain * error * tangent / (tangent @ tangent + .00004)
            delta /= max(1., float(max(abs(delta[0]) / .055, abs(delta[1]) / .16)))
            limits = self.ctrl_range[lane, 1:]
            command[lane, 1:] = np.clip(command[lane, 1:] + delta, limits[:, 0], limits[:, 1])
        return command.ravel()
