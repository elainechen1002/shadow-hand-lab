"""Alternate outer tiles on a different timing structure from the training mix."""

from .charts import Chart, Note
from .mobile_charts import QUARTET_LANES, mobile_chart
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
    return Chart("Outer Relay", tuple(notes), bpm, MOBILE_LANE_COUNT)


def sprint_chart(rng, bpm, phrases=3):
    beat = 60. / bpm
    notes = []
    time = .60
    bank = int(rng.integers(2))
    for _ in range(phrases):
        for _ in range(6):
            notes.append(Note(time, 4 if bank else 0))
            if rng.random() < .45:
                notes.append(Note(time, int(rng.integers(1, 4))))
            time += max(.110, float(rng.uniform(.35, .47)) * beat)
            bank = 1 - bank
        time += .12
    return Chart("Edge Sprint", tuple(notes), bpm, MOBILE_LANE_COUNT)


def wide_chart(rng, bpm, phrases=5):
    """Approach and leave simultaneous outer taps from alternating sides."""
    beat = 60. / bpm
    time = .60
    bank = int(rng.integers(2))
    notes = []
    for _ in range(phrases):
        edge = 4 if bank else 0
        duration = max(.105, .32 * beat) if rng.random() < .4 else 0.
        notes.append(Note(time, edge, "hold" if duration else "tap", duration))
        notes.append(Note(time, 2))
        chord = time + duration + max(.145, float(rng.uniform(.42, .53)) * beat)
        notes.extend((Note(chord, 0), Note(chord, 4)))
        if rng.random() < .6:
            notes.append(Note(chord, int(rng.choice((1, 3)))))
        follow = chord + max(.135, float(rng.uniform(.36, .48)) * beat)
        notes.extend((Note(follow, 4 - edge), Note(follow, 2)))
        time = follow + max(.135, .32 * beat)
        bank = 1 - bank
    return Chart("Wide Step Variations", tuple(notes), bpm, MOBILE_LANE_COUNT)


def quartet_chart(rng, bpm, phrases=3):
    beat = 60. / bpm
    time = .60
    notes = []
    for _ in range(phrases):
        for missing in rng.permutation(MOBILE_LANE_COUNT):
            notes.extend(Note(time, lane) for lane in QUARTET_LANES[missing])
            time += max(.150, float(rng.uniform(.50, .73)) * beat)
        time += .075
    return Chart("Four Across Variations", tuple(notes), bpm, MOBILE_LANE_COUNT)


def span_chart(rng, bpm, phrases=5):
    beat = 60. / bpm
    time = .60
    bank = int(rng.integers(2))
    notes = []
    for _ in range(phrases):
        edge = 4 if bank else 0
        opposite = 4 - edge
        tap = time + float(rng.choice((0., .075, .115, .155)))
        kind = str(rng.choice(("tap", "hold")))
        hold = max(.28, beat * float(rng.uniform(.75, 1.0)))
        overlap = max(.16, .59 * beat) if kind == "hold" else 0.
        inner = int(rng.integers(1, 4))
        notes.extend((Note(time, edge, "hold", hold), Note(tap, opposite, kind, overlap)))
        notes.append(Note(tap + .070, inner))
        if kind == "tap":
            notes.append(Note(tap + .120, opposite))
        tail = max(time + hold, tap + max(overlap, .120))
        after = tail + max(.155, .36 * beat)
        notes.extend((Note(after, opposite), Note(after, 2)))
        time = after + max(.155, .36 * beat)
        bank = 1 - bank
    return Chart("Held Reach Variations", tuple(notes), bpm, MOBILE_LANE_COUNT)


def transfer_chart(rng, bpm, phrases=6):
    beat = 60. / bpm
    time = .60
    notes = []
    for _ in range(phrases):
        edge = 4 * int(rng.integers(2))
        inner = int(rng.integers(1, 4))
        duration = float(rng.uniform(.68, .95)) * beat
        gap = float(rng.uniform(.030, .155))
        if rng.random() < .5:
            start = time + gap
            notes.extend((Note(time, edge), Note(start, 4 - edge, "hold", duration), Note(start + .085, inner)))
            tail = start + duration
        else:
            tap = time + duration + gap
            notes.extend((Note(time, edge, "hold", duration), Note(tap, 4 - edge), Note(tap, inner)))
            tail = tap + .040
        time = tail + max(.178, .45 * beat)
    return Chart("Quick Release", tuple(notes), bpm, MOBILE_LANE_COUNT)


def bridge_chart(rng, bpm, phrases=6):
    """Two outer flicks close together, approached from alternating sides."""
    beat = 60. / bpm
    time = .59
    bank = int(rng.integers(2))
    notes = []
    for _ in range(phrases):
        edge = 4 * bank
        notes.append(Note(time, edge))
        pair = time + max(.194, .49 * beat)
        first, second = (edge, 4 - edge) if rng.random() < .5 else (4 - edge, edge)
        direction = tuple(int(rng.choice((-1, 1))) for _ in range(2))
        gap = float(rng.choice((0., .018, .038, .054)))
        notes.extend((Note(pair, first, "flick", direction=direction[0]),
                      Note(pair + gap, second, "flick", direction=direction[1])))
        tail = pair + gap + .145
        if rng.random() < .60:
            support = int(rng.integers(1, 4))
            start = pair - float(rng.choice((.0, .027, .046)))
            duration = max(.22, .5 * beat)
            notes.append(Note(start, support, "hold", duration))
            tail = max(tail, start + duration)
        time = tail + max(.166, .44 * beat)
        bank = 1 - bank
    return Chart("Pulse Bridge Variations", tuple(notes), bpm, MOBILE_LANE_COUNT)


def counterstep_chart(rng, bpm, phrases=5):
    """Repeat reversals on one finger before moving to the opposite side."""
    beat = 60. / bpm
    time = .59
    bank = int(rng.integers(2))
    notes = []
    for _ in range(phrases):
        edge = 4 * bank
        swipe = int(rng.choice((1, 2, 3))) if rng.random() < .4 else edge
        support, accent = map(int, rng.choice([lane for lane in range(bank, bank + 4) if lane != swipe],
                                             size=2, replace=False))
        first = time + max(.120, .32 * beat)
        interval = max(.117, float(rng.uniform(.33, .48)) * beat)
        direction = int(rng.choice((-1, 1)))
        notes.append(Note(time, edge))
        tail = first + 2. * interval
        for index in range(3):
            notes.append(Note(first + index * interval, swipe, "flick", direction=direction * (-1)**index))
        if rng.random() < .55:
            hold = first + .042
            notes.append(Note(hold, support, "hold", tail + .085 - hold))
        notes.append(Note(first + .66 * interval, accent))
        time = tail + max(.267, .62 * beat)
        bank = 1 - bank
    return Chart("Counterstep", tuple(notes), bpm, MOBILE_LANE_COUNT)


def medley_chart(rng, bpm):
    """Play different chart families and tempos without resetting the hand."""
    sections = (
        (mobile_chart, .79, 5), (relay_chart, .94, 5), (wide_chart, .88, 6),
        (sprint_chart, 1.24, 4), (bridge_chart, 1., 7), (counterstep_chart, 1.08, 7),
        (transfer_chart, .83, 6), (span_chart, 1., 6), (quartet_chart, 1.15, 5),
    )
    notes = []
    start = .59
    for generator, rate, phrases in sections:
        section_bpm = max(85, min(220, round(bpm * rate)))
        section = generator(rng, section_bpm, phrases=phrases)
        origin = section.notes[0].time
        notes.extend(Note(start + note.time - origin, note.lane, note.kind, note.duration, note.direction)
                     for note in section.notes)
        start += max(note.end for note in section.notes) - origin + .28
    return Chart("Circuit Set", tuple(notes), lane_count=MOBILE_LANE_COUNT)
