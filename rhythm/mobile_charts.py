"""Original five-lane charts that require moving the hand between outer tiles."""

from .charts import Chart, Note
from .model import MOBILE_LANE_COUNT


MOBILE_STAGES = {
    "sweep": Chart("Crossfade", (
        Note(.60, 0), Note(.75, 1), Note(.75, 2),
        Note(1.10, 4), Note(1.27, 2), Note(1.27, 3), Note(1.43, 4),
        Note(1.79, 0, "hold", .40), Note(1.96, 2), Note(1.96, 3), Note(2.10, 3),
        Note(2.46, 4, "flick", direction=1), Note(2.67, 3, "flick", direction=-1),
        Note(3.07, 0), Note(3.07, 1),
    ), lane_count=MOBILE_LANE_COUNT),
    "spread": Chart("Wide Step", (
        Note(.60, 2), Note(.60, 4),
        Note(.90, 0), Note(.90, 4),
        Note(1.16, 0), Note(1.16, 1), Note(1.16, 3),
        Note(1.42, 0), Note(1.42, 3), Note(1.42, 4),
        Note(1.68, 1), Note(1.68, 4),
        Note(1.90, 0), Note(1.90, 4), Note(2.15, 2),
    ), lane_count=MOBILE_LANE_COUNT),
    "span": Chart("Held Reach", (
        Note(.60, 0, "hold", .46), Note(.67, 2), Note(.72, 3), Note(.72, 4), Note(.90, 4),
        Note(1.38, 4, "hold", .44), Note(1.38, 0), Note(1.49, 1), Note(1.53, 0), Note(1.69, 1),
        Note(2.13, 0, "hold", .30), Note(2.19, 4, "hold", .39), Note(2.35, 2),
        Note(2.82, 3), Note(2.82, 4),
    ), lane_count=MOBILE_LANE_COUNT),
    "bridge": Chart("Pulse Bridge", (
        Note(.47, 0), Note(.86, 0, "flick", direction=-1), Note(.86, 4, "flick", direction=1),
        Note(1.21, 4), Note(1.53, 2, "hold", .27),
        Note(1.56, 0, "flick", direction=-1), Note(1.59, 4, "flick", direction=-1),
        Note(1.76, 1), Note(2.03, 4),
        Note(2.42, 0, "flick", direction=-1), Note(2.45, 4, "flick", direction=1),
        Note(2.78, 0), Note(2.78, 2),
    ), lane_count=MOBILE_LANE_COUNT),
}

QUARTET_LANES = tuple(tuple(lane for lane in range(MOBILE_LANE_COUNT) if lane != missing)
                      for missing in range(MOBILE_LANE_COUNT))
MOBILE_STAGES["quartets"] = Chart("Four Across", tuple(
    Note(.60 + step * .25, lane)
    for step, missing in enumerate((4, 3, 1, 0, 2, 4))
    for lane in QUARTET_LANES[missing]
), lane_count=MOBILE_LANE_COUNT)


def mobile_chart(rng, bpm, stage=3, phrases=5):
    beat = 60. / bpm
    notes = []
    start = .60
    bank = int(rng.integers(2))
    for index in range(phrases):
        if index == 1 or (index > 1 and rng.random() < .79):
            bank = 1 - bank
        edge = 4 if bank else 0
        a, b, c = map(int, rng.permutation((1, 2, 3)))
        turnaround = (.24 + .10 * float(rng.random())) * beat
        notes += [Note(start, edge), Note(start + turnaround, a), Note(start + turnaround, b)]
        last = start + (.67 + .14 * float(rng.random())) * beat
        kind = str(rng.choice(("tap", "hold") if stage == 2 else ("tap", "hold", "flick")))
        lane = c if rng.random() < .5 else edge
        if kind == "hold":
            duration = .67 * beat
            notes += [Note(last, lane, kind, duration), Note(last + .39 * beat, a)]
            tail = last + duration
        elif kind == "flick":
            notes += [Note(last, lane, kind, direction=int(rng.choice((-1, 1))))]
            tail = last + .14
        else:
            notes += [Note(last, lane), Note(last, b)]
            tail = last + .035
        start = tail + max(.167, (.52 + .17 * float(rng.random())) * beat)
    return Chart("Five-lane Mix", tuple(notes), bpm, MOBILE_LANE_COUNT)
