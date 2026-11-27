# SPDX-License-Identifier: GPL-3.0-or-later
"""Built-in demo song, so the add-on works without a MIDI file.

The opening of J. S. Bach's Prelude in C major, BWV 846 (1722, public
domain). Each bar is one broken chord: five notes played as
``n1 n2 n3 n4 n5 n3 n4 n5``, twice per bar, in steady sixteenth notes.
"""

from __future__ import annotations

from .midi import Note

TITLE = "J. S. Bach - Prelude in C major, BWV 846 (opening)"

# MIDI pitches of the five chord tones of each bar (C4 = 60).
BARS = (
    (60, 64, 67, 72, 76),  # C
    (60, 62, 69, 74, 77),  # Dm7/C
    (59, 62, 67, 74, 77),  # G7/B
    (60, 64, 67, 72, 76),  # C
    (60, 64, 69, 76, 81),  # Am/C
    (60, 62, 66, 69, 74),  # D7/C
    (59, 62, 67, 74, 79),  # G/B
    (59, 60, 64, 67, 72),  # Cmaj7/B
    (57, 60, 64, 67, 72),  # Am7
    (50, 57, 62, 66, 72),  # D7
    (55, 59, 62, 67, 71),  # G
    (55, 58, 64, 67, 73),  # C#dim7/G
    (53, 57, 62, 69, 74),  # Dm/F
    (53, 56, 62, 65, 71),  # Bdim7/F
    (52, 55, 60, 67, 72),  # C/E
    (52, 53, 57, 60, 65),  # Fmaj7/E
    (50, 53, 57, 60, 65),  # Dm7
    (43, 50, 55, 59, 65),  # G7
    (48, 52, 55, 60, 64),  # C
)
FINAL_CHORD = (48, 55, 60, 64, 72)
PATTERN = (0, 1, 2, 3, 4, 2, 3, 4)


def bach_prelude(sixteenth: float = 0.2, bars: int | None = None) -> list:
    """Notes of the demo, *sixteenth* seconds per sixteenth note."""
    chosen = BARS if bars is None else BARS[: max(1, bars)]
    notes = []
    for bar, chord in enumerate(chosen):
        for half in range(2):
            for step, tone in enumerate(PATTERN):
                start = (bar * 16 + half * 8 + step) * sixteenth
                if step == 0:
                    length, velocity = 7.6 * sixteenth, 92
                elif step == 1:
                    length, velocity = 6.6 * sixteenth, 78
                else:
                    length, velocity = 0.9 * sixteenth, 66 + 6 * (step % 3)
                notes.append(Note(start, start + length, chord[tone], velocity, 0, 0))
    end = len(chosen) * 16 * sixteenth
    for i, pitch in enumerate(FINAL_CHORD):
        notes.append(Note(end, end + 16 * sixteenth, pitch, 96 - 2 * i, 0, 0))
    return notes
