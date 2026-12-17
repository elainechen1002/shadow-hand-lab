"""Judge note events exclusively from sampled fingertip contacts."""

from dataclasses import dataclass, field

import numpy as np


HIT_WINDOW = .045
FLICK_DISTANCE = .007  # metres of signed motion along the panel
FLICK_WINDOW = .145
OPEN, TRACKING, HIT, MISSED = range(4)


@dataclass(frozen=True)
class Touch:
    time: float
    finger: int
    lane: int
    down: bool


@dataclass(frozen=True)
class Result:
    index: int
    outcome: str
    time: float
    finger: int | None
    timing_ms: float | None = None
    travel_mm: float | None = None


@dataclass
class Score:
    hits: int = 0
    misses: int = 0
    extras: int = 0
    broken_holds: int = 0
    failed_flicks: int = 0
    errors_ms: list[float] = field(default_factory=list)

    @property
    def mae_ms(self):
        return float(np.mean(np.abs(self.errors_ms))) if self.errors_ms else None

    @property
    def reward(self):
        return (2 * self.hits - self.misses - .8 * self.extras
                - .6 * self.broken_holds - .4 * self.failed_flicks
                - sum(abs(error) for error in self.errors_ms) / 50)

    def record(self):
        rounded = None if self.mae_ms is None else round(self.mae_ms, 3)
        return {
            "hits": self.hits, "misses": self.misses, "extra_touches": self.extras,
            "broken_holds": self.broken_holds, "failed_flicks": self.failed_flicks,
            "timing_mae_ms": rounded, "return": round(self.reward, 3),
        }


class Judge:
    def __init__(self, chart):
        self.chart = chart
        self.score = Score()
        self.states = [OPEN] * len(chart.notes)
        self.previous = (-1,) * 4
        self.pending = set(range(len(chart.notes)))
        self.tracking = {}
        self.by_lane = tuple(tuple(i for i, note in enumerate(chart.notes) if note.lane == lane)
                             for lane in range(chart.lane_count))
        self.touches = []
        self.results = []

    def finish(self, index, time, outcome, finger=None, onset=None, distance=None):
        note = self.chart.notes[index]
        error = None if onset is None else 1000 * (onset - note.time)
        if outcome == "hit":
            self.states[index] = HIT
            self.score.hits += 1
            self.score.errors_ms.append(error)
        else:
            self.states[index] = MISSED
            self.score.misses += 1
            self.score.broken_holds += outcome == "broken_hold"
            self.score.failed_flicks += outcome == "failed_flick"
        self.pending.discard(index)
        self.tracking.pop(index, None)
        self.results.append(Result(index, outcome, time, finger, error, distance))

    def sample(self, time, lanes, pad_y):
        notes = self.chart.notes
        for index, (finger, onset, origin_y) in tuple(self.tracking.items()):
            note = notes[index]
            same_lane = lanes[finger] == note.lane
            if note.kind == "hold":
                if not same_lane:
                    self.finish(index, time, "broken_hold", finger, onset)
                elif time >= note.end - 1e-9:
                    self.finish(index, time, "hit", finger, onset)
            else:
                travel = note.direction * (pad_y[finger] - origin_y)
                if same_lane and travel >= FLICK_DISTANCE and time <= onset + FLICK_WINDOW + 1e-9:
                    self.finish(index, time, "hit", finger, onset, 1000 * travel)
                elif not same_lane or time > onset + FLICK_WINDOW + 1e-9:
                    self.finish(index, time, "failed_flick", finger, onset, 1000 * travel)

        for finger, lane in enumerate(lanes):
            previous = self.previous[finger]
            if lane < 0 <= previous:
                self.touches.append(Touch(time, finger, previous, False))
            if not previous < 0 <= lane:
                continue
            self.touches.append(Touch(time, finger, lane, True))
            possible = [
                index for index in self.by_lane[lane]
                if self.states[index] == OPEN and abs(time - notes[index].time) <= HIT_WINDOW + 1e-9
            ]
            if not possible:
                self.score.extras += 1
                continue
            index = min(possible, key=lambda candidate: abs(time - notes[candidate].time))
            note = notes[index]
            if note.kind == "tap":
                self.finish(index, time, "hit", finger, time)
            else:
                self.states[index] = TRACKING
                self.pending.remove(index)
                self.tracking[index] = finger, time, pad_y[finger]

        for index in tuple(self.pending):
            if time > notes[index].time + HIT_WINDOW + 1e-9:
                self.finish(index, time, "miss")
        self.previous = tuple(lanes)
