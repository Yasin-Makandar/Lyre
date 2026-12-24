"""The whole app without a camera, window or sound card."""

import numpy as np
import pytest
from test_playing import hand

from lyre import app as app_module
from lyre.app import App
from lyre.audio import Mixer


class FakeDetector:
    hands = ()

    def detect(self, frame, now):
        return list(self.hands)

    def close(self):
        pass


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "RECORDINGS", tmp_path)
    app = App(Mixer(48000), FakeDetector())
    yield app
    app.close()


def test_every_key_works_and_still_draws(app):
    frame = np.zeros((360, 640, 3), np.uint8)
    for i, key in enumerate("2isk1iiiissssss--+++ hh\xff"):
        assert app.press(ord(key), i)
        assert app.process(frame, 10 + i).shape == frame.shape
    assert app.string_count == 16 and app.key == 1
    assert not app.press(ord("q"), 0) and not app.press(27, 0)


def test_playing_makes_sound_and_records_it(app, tmp_path):
    for note in list(app.bank.notes.values()):
        note.result(timeout=30)
    app.press(ord("r"), 0)
    peak = 0.0
    for i, x in enumerate(np.linspace(0.1, 0.9, 20)):
        app.detector.hands = [hand(x, 0.28)]
        app.process(np.zeros((360, 640, 3), np.uint8), 10 + i / 30)
        peak = max(peak, np.abs(app.mixer.render(1600)).max())
    app.press(ord("r"), 0)
    assert 0.05 < peak <= 1
    assert len(list(tmp_path.glob("lyre-*.wav"))) == 1
