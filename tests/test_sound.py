import wave

import numpy as np
import pytest

from lyre.audio import Mixer
from lyre.music import frequency, key_chords, note_name, scale_notes
from lyre.synth import PRESETS, render_dry

RATE = 48000


def test_notes_and_scales():
    assert note_name(60) == "C4" and frequency(69) == 440
    assert scale_notes(48, "Major pentatonic", 7) == [48, 50, 52, 55, 57, 60, 62]


def test_chords_follow_the_key():
    assert [name for name, _ in key_chords(0, "Major")] == ["C", "G", "Am", "F", "Dm"]
    assert [name for name, _ in key_chords(9, "Minor")] == ["Am", "F", "C", "G", "Dm"]
    pitch_classes = {m % 12 for m in key_chords(0, "Major")[2][1]}
    assert pitch_classes == {9, 0, 4}


@pytest.mark.parametrize("preset", PRESETS, ids=lambda p: p.name)
@pytest.mark.parametrize("midi", [40, 60, 84])
def test_notes_are_in_tune_and_clean(preset, midi):
    for samples in render_dry(midi, preset, RATE):
        assert np.isfinite(samples).all() and np.abs(samples).max() < 1
        size = 2**20
        spectrum = np.abs(np.fft.rfft(samples[: 2 * RATE] * np.hanning(2 * RATE), size)) ** 2
        freqs = np.arange(len(spectrum)) * RATE / size
        target = frequency(midi)
        near = (freqs > target * 0.94) & (freqs < target * 1.06)
        measured = (freqs[near] * spectrum[near]).sum() / spectrum[near].sum()
        assert abs(1200 * np.log2(measured / target)) < 2


def constant_note(level=0.1, seconds=1.0):
    samples = np.full((int(seconds * RATE), 2), level, dtype=np.float32)
    return samples, samples


def test_delay_starts_the_note_on_time():
    mixer = Mixer(RATE)
    mixer.pluck(0, constant_note(), 1, 0.5, delay=0.015)
    out = np.concatenate([mixer.render(480) for _ in range(4)])
    assert np.flatnonzero(out[:, 0])[0] == int(0.015 * RATE)


def test_replucking_fades_the_old_note_and_damp_ends_in_silence():
    mixer = Mixer(RATE)
    mixer.pluck(0, constant_note(), 1, 0.5)
    mixer.render(480)
    mixer.pluck(0, constant_note(), 1, 0.5)
    for _ in range(10):
        mixer.render(480)
    assert len(mixer.voices) == 1
    mixer.damp()
    for _ in range(40):
        out = mixer.render(480)
    assert not mixer.voices and not out.any()


def test_output_never_clips():
    mixer = Mixer(RATE)
    for i in range(100):
        mixer.pluck(i, constant_note(0.9), 1, 1)
    assert np.abs(mixer.render(480)).max() <= 1
    assert len(mixer.voices) <= 40


def test_recording_is_saved(tmp_path):
    mixer = Mixer(RATE)
    mixer.start_recording()
    mixer.pluck(0, constant_note(), 1, 0.5)
    for _ in range(10):
        mixer.render(480)
    path = mixer.stop_recording(tmp_path / "recordings")
    with wave.open(str(path)) as file:
        assert (file.getnframes(), file.getframerate(), file.getnchannels()) == (4800, RATE, 2)
    mixer.start_recording()
    assert mixer.stop_recording(tmp_path) is None
