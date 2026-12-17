"""Alternate outer tiles on a different timing structure from the training mix."""

from .charts import Chart, Note
from .model import MOBILE_LANE_COUNT


def relay_chart(rng, bpm, phrases=6):
    beat = 60. / bpm
    notes = []
    time = .60
    bank = int(rng.integers(2))
    for _ in range(phrases):
        edge = 4 if bank else 0
        chord, follow = map(int, rng.choice((1, 2, 3), size=2, replace=False))
        kind = str(rng.choice(("tap", "hold", "flick")))
        duration = .54 * beat if kind == "hold" else 0.
        direction = int(rng.choice((-1, 1))) if kind == "flick" else 0
        notes.append(Note(time, edge, kind, duration, direction))
        if rng.random() < .6:
            notes.append(Note(time, chord))
        follow_time = time + .080 + .16 * beat * float(rng.random())
        notes.append(Note(follow_time, follow))
        tail = max(time + max(duration, .14 if kind == "flick" else 0.), follow_time + .035)
        time = tail + max(.125, .38 * beat) + float(rng.uniform(0., .035))
        bank = 1 - bank
    return Chart(f"Outer Relay {bpm} BPM", tuple(notes), bpm, MOBILE_LANE_COUNT)
