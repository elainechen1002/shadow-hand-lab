"""Original matched stress families to expose shared-wrist contact coupling."""

from rhythm.charts import Chart, Note


STRESS_FAMILIES = ("opposed_flicks", "hold_with_flicks", "flick_repeats")


def stress_chart(rng, bpm, family, phrases):
    beat = 60. / bpm
    notes = []
    for index in range(phrases):
        a, b, c, d = map(int, rng.permutation(4))
        start = .60 + index * 2.10 * beat
        direction = int(rng.choice((-1, 1)))

        def at(offset, lane, kind="tap", *, sustain=0., sign=0):
            notes.append(Note(start + offset * beat, lane, kind, sustain * beat, sign))

        if family == "opposed_flicks":
            at(0., a, "flick", sign=direction)
            at(0., b, "flick", sign=-direction)
            at(.73, d)
            at(1.02, c, "flick", sign=direction)
            at(1.55, b)
        elif family == "hold_with_flicks":
            at(0., a, "hold", sustain=1.5)
            at(.36, b, "flick", sign=direction)
            at(.80, c, "flick", sign=-direction)
            at(1.19, b)
            at(1.19, d)
        elif family == "flick_repeats":
            at(0., a, "flick", sign=-1)
            at(.28, b)
            at(.64, a, "flick", sign=1)
            at(1.10, a, "flick", sign=-1)
            at(1.52, c)
        else:
            raise ValueError(f"Unknown stress family: {family}")
    return Chart(f"{family.replace('_', ' ').title()} {bpm} BPM", tuple(notes), bpm)
