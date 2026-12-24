"""Simulated hands moving through the real tracker and instruments."""

import numpy as np
import pytest

from lyre.instruments import Guitar, Harp
from lyre.tracking import HandTracker

ASPECT = 9 / 16
DT = 1 / 30


def hand(x, y, fingers=(0, 1, 0, 0, 0), pinch=False):
    """A detection whose index fingertip (or pinch) is at x, y."""
    size = 0.12
    p = np.zeros((21, 3))
    for f in range(1, 5):
        base = np.array([(f - 1) * 0.25, -1.0, 0])
        for j in range(4):
            if fingers[f]:
                p[1 + 4 * f + j] = base + [0, -0.3 * j, 0]
            else:
                p[1 + 4 * f + j] = base + [[0, 0, 0], [0, -0.4, 0], [0, -0.3, 0.3], [0, 0.0, 0.3]][j]
    p[1:5] = [[-0.2, -0.2, 0], [-0.4, -0.4, 0], [-0.6, -0.6, 0], [-0.8, -0.8, 0] if fingers[0] else [0.35, -0.8, 0.3]]
    if pinch:
        p[5:9] = [[0, -1, 0], [-0.1, -1.35, 0], [-0.25, -1.5, 0], [-0.45, -1.4, 0]]
        p[4] = [-0.45, -1.3, 0]
        anchor = (p[4] + p[8]) / 2
    else:
        anchor = p[8]
    points = (p - anchor)[:, :2] * size + [x, y]
    return points, p * 0.09


class Player:
    def __init__(self, instrument):
        self.instrument, self.tracker, self.now = instrument, HandTracker(), 10.0
        self.plucks, self.damps = [], 0

    def show(self, *hands):
        self.now += DT
        frame = self.instrument.update(self.tracker.update(list(hands), self.now), self.tracker, self.now)
        self.plucks += frame.plucks
        self.damps += frame.damp
        return frame

    @property
    def played(self):
        return [p.string for p in self.plucks]


@pytest.fixture
def harp():
    return Player(Harp(ASPECT, 48, "Major pentatonic", 15))


@pytest.fixture
def guitar():
    return Player(Guitar(ASPECT, 0, "Major"))


def sweep(player, x0, x1, frames, y=0.28, **kw):
    for x in np.linspace(x0, x1, frames):
        player.show(hand(x, y, **kw))
    for _ in range(4):
        player.show(hand(x1, y, **kw))


@pytest.mark.parametrize("frames", [6, 10, 40])
def test_sweep_plays_every_string_once_in_order(harp, frames):
    sweep(harp, 0.03, 0.97, frames)
    assert harp.played == list(range(15))


def test_sweep_back_plays_in_reverse(harp):
    sweep(harp, 0.97, 0.03, 10)
    assert harp.played == list(reversed(range(15)))


def test_fast_sweep_is_spread_in_time_and_louder(harp):
    sweep(harp, 0.03, 0.97, 6)
    in_one_frame = [p for p in harp.plucks if p.delay > 0]
    assert in_one_frame and all(p.delay <= 0.06 for p in harp.plucks)
    slow = Player(Harp(ASPECT, 48, "Major pentatonic", 15))
    sweep(slow, 0.03, 0.97, 80)
    assert np.mean([p.velocity for p in harp.plucks]) > 1.5 * np.mean([p.velocity for p in slow.plucks])


def test_resting_jittery_finger_is_silent(harp):
    rng = np.random.default_rng(1)
    x = harp.instrument.strings[7].start[0]
    for _ in range(150):
        harp.show(hand(x + rng.normal(0, 0.0015), 0.28))
    assert harp.played == []


def test_fist_and_outside_moves_are_silent(harp):
    sweep(harp, 0.03, 0.97, 12, fingers=(0, 0, 0, 0, 0))
    sweep(harp, 0.97, 0.03, 12, y=0.53)
    assert harp.played == []


def test_sweep_survives_dropped_frames(harp):
    xs = np.linspace(0.03, 0.97, 15)
    for i, x in enumerate(xs):
        harp.show(*([] if i in (6, 7) else [hand(x, 0.28)]))
    for _ in range(4):
        harp.show(hand(0.97, 0.28))
    assert harp.played == list(range(15))


def pull(player, string, distance):
    x = player.instrument.strings[string].start[0]
    for _ in range(4):
        player.show(hand(x, 0.28))
    for d in np.linspace(0, distance, 8):
        player.show(hand(x + d, 0.28, pinch=True))
    held = player.instrument.strings[string].pulled_to
    for _ in range(10):
        player.show(hand(x + distance, 0.28))
    return held


def test_pinch_pull_release_plucks_only_that_string(harp):
    held = pull(harp, 7, 0.08)
    assert held is not None and held[0] > harp.instrument.strings[7].start[0] + 0.04
    assert harp.played == [7]
    assert harp.instrument.strings[7].pulled_to is None


def test_longer_pull_is_louder(harp):
    pull(harp, 7, 0.03)
    for _ in range(10):
        harp.show()  # leave the picture, or moving to the next string would play the ones between
    pull(harp, 4, 0.10)
    assert harp.played == [7, 4]
    assert harp.plucks[1].velocity > harp.plucks[0].velocity + 0.2


def test_overstretched_string_slips_out_once(harp):
    pull(harp, 5, 0.3)
    assert harp.played == [5]


def test_losing_a_hand_lets_go_silently(harp):
    x = harp.instrument.strings[7].start[0]
    for d in (0, 0, 0.02, 0.05):
        harp.show(hand(x + d, 0.28, pinch=True))
    for _ in range(10):
        harp.show()
    assert harp.played == [] and harp.instrument.strings[7].pulled_to is None


def test_two_fists_damp_once(harp):
    fist = dict(fingers=(0, 0, 0, 0, 0))
    for _ in range(10):
        harp.show(hand(0.2, 0.3, **fist), hand(0.8, 0.3, **fist))
    assert harp.damps == 1


@pytest.mark.parametrize("count", [1, 2, 3, 4, 5])
def test_finger_count_selects_chord(guitar, count):
    fingers = (1, 1, 1, 1, 1) if count == 5 else (0,) + tuple(int(i < count) for i in range(4))
    for _ in range(6):
        guitar.show(hand(0.2, 0.2, fingers=fingers))
    assert guitar.instrument.label == ["C", "G", "Am", "F", "Dm"][count - 1]


def test_strum_down_and_up(guitar):
    for y in [0.1, 0.1, *np.linspace(0.1, 0.5, 5), 0.5, 0.5, 0.5]:
        guitar.show(hand(0.7, y))
    assert guitar.played == [0, 1, 2, 3, 4, 5]
    for y in [*np.linspace(0.5, 0.1, 5), 0.1, 0.1, 0.1]:
        guitar.show(hand(0.7, y))
    assert guitar.played[6:] == [5, 4, 3, 2, 1, 0]


def test_chord_stays_when_hand_leaves_and_fist_mutes(guitar):
    for _ in range(6):
        guitar.show(hand(0.2, 0.2, fingers=(0, 1, 1, 0, 0)))
    for _ in range(12):
        guitar.show()
    assert guitar.instrument.label == "G" and guitar.damps == 0
    for _ in range(8):
        guitar.show(hand(0.2, 0.2, fingers=(0, 0, 0, 0, 0)))
    assert guitar.damps == 1 and guitar.instrument.label == "G"
