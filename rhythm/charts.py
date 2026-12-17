"""Original charts and seeded training and evaluation phrases."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, order=True)
class Note:
    time: float
    lane: int
    kind: str = "tap"
    duration: float = 0.
    direction: int = 0

    @property
    def end(self):
        return self.time + self.duration


@dataclass(frozen=True)
class Chart:
    name: str
    notes: tuple[Note, ...]
    bpm: int | None = None
    lane_count: int = 4

    def __post_init__(self):
        object.__setattr__(self, "notes", tuple(sorted(self.notes)))
        if self.lane_count not in (4, 5):
            raise ValueError("A chart must have four or five lanes.")
        previous = [-1.] * self.lane_count
        for note in self.notes:
            if (note.lane not in range(self.lane_count) or not np.isfinite(note.end) or note.time < 0
                    or note.kind not in {"tap", "hold", "flick"}
                    or (note.kind == "hold" and note.duration < .10)
                    or (note.kind != "hold" and note.duration != 0)
                    or (note.kind == "flick" and note.direction not in (-1, 1))
                    or (note.kind != "flick" and note.direction != 0)):
                raise ValueError(f"Invalid rhythm note {note}")
            if note.time <= previous[note.lane]:
                raise ValueError(f"Overlapping notes in lane {note.lane}")
            previous[note.lane] = note.end

    @property
    def end(self):
        return max((note.end for note in self.notes), default=0.) + .30


STAGES = {
    "basics": Chart("First Contact", (
        Note(.75, 0), Note(1.10, 1), Note(1.45, 2), Note(1.80, 3),
        Note(2.20, 0), Note(2.20, 3), Note(2.63, 1), Note(2.63, 2),
    )),
    "signature": Chart("Held Line", (
        Note(.82, 0, "hold", .92), Note(1.08, 1), Note(1.08, 2), Note(1.36, 2),
    )),
    "flicks": Chart("Switchback", (
        Note(.75, 0, "flick", direction=1), Note(1.05, 1, "flick", direction=-1),
        Note(1.35, 3, "flick", direction=1), Note(1.62, 2, "flick", direction=-1),
        Note(1.86, 0), Note(1.86, 3), Note(2.05, 0), Note(2.18, 0),
    )),
}

TRAIN_TEMPOS = (106, 128, 156)
TEST_TEMPOS = (100, 145, 185)
TEST_SEED = 917_400


def generated_chart(rng, bpm, stage=3, phrases=5):
    beat = 60. / bpm
    notes = []
    patterns = (0, 1, 2) if stage == 2 else (0, 1, 2, 3)
    for index in range(phrases):
        a, b, c, d = map(int, rng.permutation(4))
        time = .58 + index * 1.52 * beat
        pattern = int(rng.choice(patterns))
        if pattern == 0:
            notes += [Note(time, a, "hold", 1.16*beat), Note(time+.38*beat, b),
                      Note(time+.38*beat, c), Note(time+.70*beat, c)]
        elif pattern == 1:
            notes += [Note(time, a), Note(time, b), Note(time+.24*beat, a),
                      Note(time+.55*beat, d), Note(time+.74*beat, a)]
        elif pattern == 2:
            notes += [Note(time, a), Note(time+.26*beat, a), Note(time+.49*beat, b),
                      Note(time+.72*beat, b), Note(time+.72*beat, c)]
        else:
            direction = int(rng.choice((-1, 1)))
            notes += [Note(time, a, "flick", direction=direction), Note(time+.40*beat, b),
                      Note(time+.69*beat, c, "flick", direction=-direction), Note(time+.92*beat, d)]
    return Chart(f"Practice {bpm} BPM", tuple(notes), bpm)


def held_out_charts(per_tempo):
    return tuple(
        generated_chart(np.random.default_rng(TEST_SEED + bpm*1000 + trial), bpm)
        for bpm in TEST_TEMPOS for trial in range(per_tempo)
    )
