"""Coordinate simultaneous same-direction flicks without changing judge times."""

from collections import defaultdict
from dataclasses import replace

from rhythm.judge import HIT_WINDOW


class ParallelFlickControl:
    def __init__(self, action, toward_stagger, away_stagger, wrist_gain, away_requires_hold):
        self.finger_action = action
        self.toward_stagger = toward_stagger
        self.away_stagger = away_stagger
        self.wrist_gain = wrist_gain
        self.away_requires_hold = away_requires_hold

    def action(self, observation):
        groups = defaultdict(list)
        for notes in observation.preview:
            for note in notes:
                if note.kind == "flick":
                    groups[note.time, note.direction].append(note)

        updated = {}
        for (time, direction), group in groups.items():
            if len(group) < 2:
                continue
            stagger = self.toward_stagger if direction == 1 else self.away_stagger
            if direction == -1 and self.away_requires_hold and not any(
                note.kind == "hold" and note.time <= time <= note.end
                for notes in observation.preview for note in notes
            ):
                stagger = 0.
            if not stagger and (direction == -1 or not self.wrist_gain):
                continue
            for index, note in enumerate(group):
                offset = stagger * (2. * index / (len(group) - 1) - 1.)
                updated[note] = replace(note, time=note.time + offset)
        if not updated:
            return self.finger_action(observation)
        preview = tuple(tuple(sorted(updated.get(note, note) for note in notes)) for notes in observation.preview)
        commands = self.finger_action(replace(observation, preview=preview)).reshape(4, 3)
        correction = min(.10, max(0., -self.wrist_gain * observation.wrist_pitch))
        if correction:
            for note in updated.values():
                lane = note.lane
                if (note.direction == 1 and observation.contacts[lane] == lane and commands[lane, 1] >= .34
                        and abs(observation.contact_start[lane] - note.time) <= HIT_WINDOW):
                    commands[lane, 1] += correction
        return commands.ravel()
