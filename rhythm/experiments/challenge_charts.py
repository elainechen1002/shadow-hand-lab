"""Charts that combine interactions absent from the original training families."""

from rhythm.charts import Chart, Note


CHALLENGE_FAMILIES = ("staggered_flicks", "two_holds", "variable_repeats", "wide_chords")


def challenge_chart(rng, bpm, family, phrases):
    beat = 60. / bpm
    notes = []
    if family not in CHALLENGE_FAMILIES:
        raise ValueError(f"Unknown challenge chart family {family}")
    for index in range(phrases):
        a, b, c, d = map(int, rng.permutation(4))
        start = .62 + index * 2.5 * beat
        direction = int(rng.choice((-1, 1)))

        def at(offset, lane, kind="tap", *, hold=0., sign=0):
            notes.append(Note(start + offset * beat, lane, kind, hold * beat, sign))

        if family == "staggered_flicks":
            # Quantize neither offset to the controller's 4 ms update period.
            shift = float(rng.uniform(.008, .034)) / beat
            at(.20, a, "flick", sign=direction)
            at(.20 + shift, b, "flick", sign=-direction)
            at(.58, c)
            at(1.03, d, "flick", sign=-direction)
            at(1.56, a)
        elif family == "two_holds":
            at(0., a, "hold", hold=1.55)
            at(.16, b, "hold", hold=1.22)
            at(.48, c, "flick", sign=direction)
            at(.48, d, "flick", sign=-direction)
            at(1.17, c)
            at(1.17, d)
        elif family == "variable_repeats":
            gap = float(rng.uniform(.43, .72))
            at(0., a, "flick", sign=direction)
            at(.28, b)
            at(gap, a, "flick", sign=-direction)
            at(gap + float(rng.uniform(.43, .62)), a, "flick", sign=direction)
            at(1.54, c)
        elif family == "wide_chords":
            at(0., a)
            at(0., b)
            at(0., c)
            at(0., d)
            at(.25, a, "hold", hold=1.22)
            at(.56, b)
            at(.56, c)
            at(.56, d)
            at(.82, b)
    return Chart(f"{family.replace('_', ' ').title()} {bpm} BPM", tuple(notes), bpm)
