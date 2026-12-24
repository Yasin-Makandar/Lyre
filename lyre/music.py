"""Scales, chords and note names. Pitches are MIDI note numbers (60 = C4)."""

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

SCALES = {
    "Major pentatonic": (0, 2, 4, 7, 9),
    "Minor pentatonic": (0, 3, 5, 7, 10),
    "Major": (0, 2, 4, 5, 7, 9, 11),
    "Minor": (0, 2, 3, 5, 7, 8, 10),
    "Hirajoshi": (0, 2, 3, 7, 8),
    "Bhairav": (0, 1, 4, 5, 7, 8, 11),
}

# Chords for 1..5 raised fingers, as (semitones above the key, is_minor).
# Any order of these works together; 1-2-3-4 is the classic pop progression.
MAJOR_KEY_CHORDS = ((0, False), (7, False), (9, True), (5, False), (2, True))  # I V vi IV ii
MINOR_KEY_CHORDS = ((0, True), (8, False), (3, False), (10, False), (5, True))  # i VI III VII iv

LOWEST_GUITAR_NOTE = 40  # E2


def note_name(midi: int) -> str:
    return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}"


def frequency(midi: float) -> float:
    return 440.0 * 2.0 ** ((midi - 69) / 12)


def scale_notes(root: int, scale: str, count: int) -> list[int]:
    steps = SCALES[scale]
    return [root + 12 * (i // len(steps)) + steps[i % len(steps)] for i in range(count)]


def key_chords(key: int, scale: str) -> list[tuple[str, list[int]]]:
    """The five (name, six string pitches) chords available in a key."""
    minor_key = 4 not in SCALES[scale]
    chords = []
    for offset, minor in MINOR_KEY_CHORDS if minor_key else MAJOR_KEY_CHORDS:
        pitch_class = (key + offset) % 12
        root = LOWEST_GUITAR_NOTE + (pitch_class - LOWEST_GUITAR_NOTE) % 12
        third = 15 if minor else 16
        # Same shape as a guitar barre chord.
        voicing = [root + step for step in (0, 7, 12, third, 19, 24)]
        chords.append((NOTE_NAMES[pitch_class] + ("m" if minor else ""), voicing))
    return chords
