"""Turns hand movements into plucked strings."""

from dataclasses import dataclass, field

import numpy as np

from .music import key_chords, scale_notes
from .tracking import INDEX_TIP, Hand, HandTracker

MAX_SPREAD = 0.06  # seconds over which strings crossed in one frame are spread


@dataclass(eq=False)
class String:
    start: np.ndarray
    end: np.ndarray
    midi: int
    energy: float = 0.0  # how strongly it was last plucked
    plucked_at: float = -100.0
    pulled_to: np.ndarray | None = None  # where a pinch is holding it


@dataclass
class Pluck:
    string: int
    velocity: float  # 0..1
    position: float  # 0..1 along the string
    point: np.ndarray
    delay: float = 0.0


@dataclass
class Frame:
    """What happened in one camera frame."""

    plucks: list[Pluck] = field(default_factory=list)
    damp: bool = False


class CrossingDetector:
    """Reports which parallel strings a moving point passes through."""

    def __init__(self, positions: np.ndarray, margin: float):
        self.positions = positions
        self.margin = margin  # a resting finger has to move this far to count
        self.sides: dict = {}

    def reset(self, key) -> None:
        self.sides.pop(key, None)

    def update(self, key, before: float, after: float) -> list[tuple[int, float]]:
        """(string, fraction of the movement at which it was crossed), in playing order."""
        side = self.sides.get(key)
        if side is None:
            self.sides[key] = after > self.positions
            return []
        crossed = np.where(side, after < self.positions - self.margin, after > self.positions + self.margin)
        self.sides[key] = side ^ crossed
        if not crossed.any():
            return []
        travel = after - before
        hits = []
        for i in np.flatnonzero(crossed):
            fraction = (self.positions[i] - before) / travel if travel else 0.0
            hits.append((int(i), float(np.clip(fraction, 0, 1))))
        # Order by position, not fraction: clipped fractions can tie.
        return sorted(hits, key=lambda hit: hit[0], reverse=bool(side[hits[0][0]]))


def speed_to_velocity(speed: float) -> float:
    return float(np.clip(0.15 + 0.85 * (speed / 2.0) ** 0.7, 0, 1))


def spread_delays(fractions: list[float], dt: float) -> list[float]:
    """Keeps the rhythm of a fast sweep that crossed several strings in one frame."""
    return [min((f - fractions[0]) * dt, MAX_SPREAD) for f in fractions]


class Harp:
    """Vertical strings. Sweep open fingers across them, or pinch, pull and let go."""

    name = "Harp"
    hint = "Sweep fingertips across strings  |  Pinch, pull and release  |  Two fists: silence"
    MIN_SPEED = 0.10
    REPEAT_GAP = 0.07  # several fingers sweeping together should not stutter a string
    AFTER_PINCH = 0.18  # opening the fingers again must not strum the neighbours

    def __init__(self, aspect: float, root: int, scale: str, count: int):
        self.aspect = aspect
        notes = scale_notes(root, scale, count)
        xs = np.linspace(0.07, 0.93, count)
        self.spacing = float(xs[1] - xs[0])
        self.top, self.bottom = 0.14 * aspect, 0.84 * aspect
        self.strings = [String(np.array([x, self.top]), np.array([x, self.bottom]), m) for x, m in zip(xs, notes)]
        self.max_pull = min(0.14, 2.5 * self.spacing)
        self.crossings = CrossingDetector(xs, margin=min(0.005, self.spacing * 0.1))
        self.held: dict[int, int] = {}  # hand -> string
        self.was_pinching: dict[int, bool] = {}
        self.quiet_until: dict[int, float] = {}
        self.silenced = False

    @property
    def pitches(self) -> list[int]:
        return [s.midi for s in self.strings]

    @property
    def label(self) -> str:
        return ""

    def _along(self, y: float) -> float:
        return (y - self.top) / (self.bottom - self.top)

    def _let_go(self, hand_id: int, out: Frame | None) -> None:
        index = self.held.pop(hand_id)
        string = self.strings[index]
        point, string.pulled_to = string.pulled_to, None
        pull = abs(point[0] - string.start[0]) / self.max_pull
        if out is not None and pull > 0.06:
            velocity = 0.2 + 0.8 * min(pull, 1.0) ** 0.8
            along = float(np.clip(self._along(point[1]), 0, 1))
            out.plucks.append(Pluck(index, velocity, along, point))

    def _pinch(self, hand: Hand, now: float, out: Frame) -> None:
        point = hand.pinch_point
        started = hand.pinching and not self.was_pinching.get(hand.id, False)
        self.was_pinching[hand.id] = hand.pinching
        if started and self.top <= point[1] <= self.bottom:
            nearest = int(np.argmin([abs(point[0] - s.start[0]) for s in self.strings]))
            near = abs(point[0] - self.strings[nearest].start[0]) < max(0.8 * self.spacing, 0.03)
            if near and nearest not in self.held.values():
                self.held[hand.id] = nearest
        if hand.id in self.held:
            string = self.strings[self.held[hand.id]]
            if hand.pinching:
                string.pulled_to = np.array([point[0], np.clip(point[1], self.top, self.bottom)])
            if not hand.pinching or abs(point[0] - string.start[0]) > self.max_pull:
                # Released, or stretched so far that it slips out of the fingers.
                self._let_go(hand.id, out)
        if hand.pinching:
            self.quiet_until[hand.id] = now + self.AFTER_PINCH

    def update(self, hands: list[Hand], tracker: HandTracker, now: float) -> Frame:
        out = Frame()
        for hand_id in [h for h in self.held if not tracker.is_alive(h)]:
            self._let_go(hand_id, None)
        for table in (self.was_pinching, self.quiet_until):
            for hand_id in [h for h in table if not tracker.is_alive(h)]:
                del table[hand_id]
        for key in [k for k in self.crossings.sides if not tracker.is_alive(k[0])]:
            self.crossings.reset(key)

        for hand in hands:
            self._pinch(hand, now, out)
            # Fingers closing towards a pinch are aiming at a string, not playing it.
            quiet = now < self.quiet_until.get(hand.id, 0.0) or hand.closing
            for finger in range(1, 5):
                tip = 4 * finger + 4
                before, after = hand.previous_aim[tip], hand.aim[tip]
                hits = self.crossings.update((hand.id, finger), before[0], after[0])
                speed = float(np.linalg.norm(hand.velocity[tip]))
                if not hits or quiet or not hand.extended[finger] or speed < self.MIN_SPEED:
                    continue
                for (index, fraction), delay in zip(hits, spread_delays([f for _, f in hits], hand.dt)):
                    y = before[1] + fraction * (after[1] - before[1])
                    string = self.strings[index]
                    if not self.top <= y <= self.bottom or string.pulled_to is not None:
                        continue
                    if now + delay - string.plucked_at < self.REPEAT_GAP:
                        continue
                    string.plucked_at = now + delay
                    point = np.array([string.start[0], y])
                    out.plucks.append(Pluck(index, speed_to_velocity(speed), self._along(y), point, delay))

        both_fists = len(hands) == 2 and all(h.fist for h in hands)
        out.damp = both_fists and not self.silenced
        self.silenced = both_fists
        return _finish(self.strings, out, now)


class Guitar:
    """Raised fingers on the left choose a chord; the right hand strums six strings."""

    name = "Guitar"
    hint = "Left: raise 1-5 fingers for a chord, fist to mute  |  Right: strum with your index finger"
    MIN_SPEED = 0.12
    REPEAT_GAP = 0.05
    CHORD_HOLD = 0.07  # a new finger count must last this long
    STRUM_LEFT, STRUM_RIGHT = 0.46, 0.96

    def __init__(self, aspect: float, key: int, scale: str):
        self.aspect = aspect
        self.chords = key_chords(key, scale)
        self.chord = 0
        ys = np.linspace(0.28, 0.74, 6) * aspect
        self.spacing = float(ys[1] - ys[0])
        self.strings = [
            String(np.array([self.STRUM_LEFT, y]), np.array([self.STRUM_RIGHT, y]), m)
            for y, m in zip(ys, self.chords[0][1])
        ]
        self.crossings = CrossingDetector(ys, margin=0.005)
        self.candidate, self.candidate_since = -1, 0.0
        self.muted = False

    @property
    def pitches(self) -> list[int]:
        return [midi for _, voicing in self.chords for midi in voicing]

    @property
    def label(self) -> str:
        return self.chords[self.chord][0]

    def _choose_chord(self, hand: Hand, now: float, out: Frame) -> None:
        count = 0 if hand.fist else int(hand.extended.sum())
        if count != self.candidate:
            self.candidate, self.candidate_since = count, now
        if now - self.candidate_since < self.CHORD_HOLD:
            return
        out.damp = count == 0 and not self.muted
        self.muted = count == 0
        if count:
            self.chord = count - 1
            for string, midi in zip(self.strings, self.chords[self.chord][1]):
                string.midi = midi

    def update(self, hands: list[Hand], tracker: HandTracker, now: float) -> Frame:
        out = Frame()
        for hand_id in [k for k in self.crossings.sides if not tracker.is_alive(k)]:
            self.crossings.reset(hand_id)
        fretting = [h for h in hands if h.center[0] < self.STRUM_LEFT]
        if fretting:
            self._choose_chord(min(fretting, key=lambda h: h.center[0]), now, out)
        else:
            self.candidate = -1
            self.muted = False

        for hand in hands:
            if hand in fretting:
                self.crossings.reset(hand.id)
                continue
            before, after = hand.previous_aim[INDEX_TIP], hand.aim[INDEX_TIP]
            hits = self.crossings.update(hand.id, before[1], after[1])
            speed = float(np.linalg.norm(hand.velocity[INDEX_TIP]))
            if not hits or speed < self.MIN_SPEED:
                continue
            for (index, fraction), delay in zip(hits, spread_delays([f for _, f in hits], hand.dt)):
                x = before[0] + fraction * (after[0] - before[0])
                string = self.strings[index]
                if not self.STRUM_LEFT <= x <= self.STRUM_RIGHT or now + delay - string.plucked_at < self.REPEAT_GAP:
                    continue
                along = (x - self.STRUM_LEFT) / (self.STRUM_RIGHT - self.STRUM_LEFT)
                point = np.array([x, string.start[1]])
                # Six strings at once are loud, so strum a little softer.
                out.plucks.append(Pluck(index, 0.8 * speed_to_velocity(speed), along, point, delay))
        return _finish(self.strings, out, now)


def _finish(strings: list[String], out: Frame, now: float) -> Frame:
    for pluck in out.plucks:
        strings[pluck.string].energy = pluck.velocity
        strings[pluck.string].plucked_at = now + pluck.delay
    if out.damp:
        for string in strings:
            string.energy = 0.0
    return out
