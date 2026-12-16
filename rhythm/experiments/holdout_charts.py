"""Independent chart structure for testing generalization beyond training phrases."""

import numpy as np

from rhythm.charts import Chart, Note


HOLDOUT_FAMILIES = ("mixed_phrases", "parallel_flicks")


def mixed_phrases(rng, bpm, phrases):
    beat = 60. / bpm
    notes = []
    available_at = np.zeros(4)
    time = .6
    for _ in range(7 * phrases):
        lanes = np.flatnonzero(available_at <= time)
        if len(lanes):
            count = min(len(lanes), int(rng.choice((1, 2, 3, 4), p=(.63, .25, .09, .03))))
            for lane_value in rng.choice(lanes, count, replace=False):
                lane = int(lane_value)
                kind = str(rng.choice(("tap", "hold", "flick"), p=(.52, .18, .30)))
                if kind == "hold":
                    duration = float(beat * rng.uniform(.64, 1.42))
                    notes.append(Note(time, lane, kind, duration))
                    available_at[lane] = time + duration + .060
                elif kind == "flick":
                    notes.append(Note(time, lane, kind, direction=int(rng.choice((-1, 1)))))
                    available_at[lane] = time + .173
                else:
                    notes.append(Note(time, lane))
                    available_at[lane] = time + .076
        time += beat * float(rng.choice((.22, .28, .35, .47, .61)))
    return Chart(f"Mixed Phrases {bpm} BPM", tuple(notes), bpm)


def parallel_flicks(rng, bpm, phrases):
    beat = 60. / bpm
    notes = []
    for index in range(phrases):
        a, b, c, d = map(int, rng.permutation(4))
        direction = int(rng.choice((-1, 1)))
        time = .6 + index * 2.65 * beat
        notes.extend((Note(time, a, "hold", 1.52*beat),
                      Note(time + .34*beat, b, "flick", direction=direction),
                      Note(time + .34*beat, c, "flick", direction=direction),
                      Note(time + .86*beat, d), Note(time + 1.31*beat, b), Note(time + 1.31*beat, c)))
    return Chart(f"Parallel Flicks {bpm} BPM", tuple(notes), bpm)


def holdout_chart(rng, bpm, family, phrases):
    if family == "mixed_phrases":
        return mixed_phrases(rng, bpm, phrases)
    if family == "parallel_flicks":
        return parallel_flicks(rng, bpm, phrases)
    raise ValueError(f"Unknown holdout chart family {family}")
