"""Draws the strings, hands and on-screen text over the camera picture."""

import colorsys
from dataclasses import dataclass

import cv2
import numpy as np

from .instruments import Pluck, String
from .tracking import Hand

BONES = (
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)
WHITE = (245, 245, 245)
DIM = (165, 160, 155)
GOLD = (90, 200, 255)
RED = (70, 70, 240)
RIPPLE_SECONDS = 0.5


def string_color(midi: int) -> tuple[int, int, int]:
    """Octaves share a hue, moving around the colour wheel with the pitch class."""
    hue = (midi % 12) / 12 * 0.8 + 0.04
    r, g, b = colorsys.hls_to_rgb(hue, 0.66, 0.85)
    return int(b * 255), int(g * 255), int(r * 255)


@dataclass
class _Ripple:
    point: np.ndarray
    color: tuple[int, int, int]
    born: float
    strength: float


class Renderer:
    def __init__(self):
        self.font = cv2.FontFace("sans")
        self.ripples: list[_Ripple] = []

    def add_pluck(self, pluck: Pluck, midi: int, now: float) -> None:
        self.ripples.append(_Ripple(pluck.point, string_color(midi), now + pluck.delay, pluck.velocity))

    def text(self, image, text: str, x: float, y: float, size: int, color=WHITE, weight: int = 400, anchor: float = 0) -> None:
        """`anchor` 0 puts x at the left edge of the text, 0.5 at its centre, 1 at its right."""
        if anchor:
            box = cv2.getTextSize((0, 0), text, (0, 0), self.font, size, weight)
            x -= anchor * box[2]
        cv2.putText(image, text, (int(x), int(y)), color, self.font, size, weight)

    def _string_shape(self, string: String, spacing: float, now: float, scale: float) -> list[np.ndarray]:
        """Pixel polylines: the string, plus its blurred edges while it vibrates."""
        if string.pulled_to is not None:
            return [np.array([string.start, string.pulled_to, string.end]) * scale]
        age = now - string.plucked_at
        swing = 0.32 * spacing * string.energy * np.exp(-age / 0.55) if age >= 0 else 0.0
        if swing * scale < 0.5:
            return [np.array([string.start, string.end]) * scale]
        u = np.linspace(0, 1, 25)[:, None]
        along = string.end - string.start
        across = np.array([along[1], -along[0]]) / np.linalg.norm(along)
        line = string.start + u * along
        bump = np.sin(np.pi * u) * swing * across
        return [(line + bump * k) * scale for k in (np.sin(age * 70), 1, -1)]

    def draw(self, frame: np.ndarray, strings: list[String], spacing: float, hands: list[Hand], now: float) -> np.ndarray:
        height, width = frame.shape[:2]
        glow = np.zeros((height // 4, width // 4, 3), dtype=np.uint8)

        def polyline(image, points, color, thickness):
            cv2.polylines(image, [np.round(points * 8).astype(np.int32)], False, color, thickness, cv2.LINE_AA, 3)

        shapes = []
        for string in strings:
            color = string_color(string.midi)
            lines = self._string_shape(string, spacing, now, width)
            active = len(lines) > 1 or string.pulled_to is not None
            polyline(glow, lines[0] / 4, color, 3 if active else 1)
            shapes.append((lines, color, active))

        canvas = self._light_up(frame, glow, now)

        for lines, color, active in shapes:
            for edge in lines[1:]:
                polyline(canvas, edge, tuple(int(c * 0.6) for c in color), 1)
            polyline(canvas, lines[0], WHITE if active else color, 2)

        for hand in hands:
            self._draw_hand(canvas, hand, width)
        return canvas

    def _light_up(self, frame: np.ndarray, glow: np.ndarray, now: float) -> np.ndarray:
        """The dimmed picture with ripples and a quarter-size glow layer on top."""
        height, width = frame.shape[:2]
        self.ripples = [r for r in self.ripples if now - r.born < RIPPLE_SECONDS]
        for ripple in self.ripples:
            age = (now - ripple.born) / RIPPLE_SECONDS
            if age >= 0:
                center = tuple(int(v) for v in ripple.point * width / 4)
                color = tuple(int(c * (1 - age)) for c in ripple.color)
                cv2.circle(glow, center, int((4 + 22 * age) * (0.5 + ripple.strength)), color, 2, cv2.LINE_AA)
        glow = cv2.convertScaleAbs(cv2.GaussianBlur(glow, (0, 0), 2.2), alpha=1.6)
        return cv2.add(cv2.convertScaleAbs(frame, alpha=0.42), cv2.resize(glow, (width, height)))

    def _draw_hand(self, canvas: np.ndarray, hand: Hand, width: int) -> None:
        points = np.round(hand.points * width).astype(int)
        for a, b in BONES:
            cv2.line(canvas, tuple(map(int, points[a])), tuple(map(int, points[b])), (150, 140, 130), 1, cv2.LINE_AA)
        for finger in range(5):
            tip = tuple(map(int, points[4 * finger + 4]))
            if hand.extended[finger] and not hand.pinching:
                cv2.circle(canvas, tip, 7, GOLD, -1, cv2.LINE_AA)
            else:
                cv2.circle(canvas, tip, 5, DIM, 1, cv2.LINE_AA)
        if hand.pinching:
            center = tuple(int(v) for v in hand.pinch_point * width)
            cv2.circle(canvas, center, 12, GOLD, 2, cv2.LINE_AA)

    def panel(self, canvas: np.ndarray, lines: list[tuple[str, str]], title: str) -> None:
        """Centred help box with (key, meaning) rows."""
        height, width = canvas.shape[:2]
        row = 29
        w, h = 780, 84 + row * len(lines)
        x, y = (width - w) // 2, max((height - h) // 2, 0)
        box = canvas[y : y + h, x : x + w]
        box[:] = cv2.convertScaleAbs(box, alpha=0.2)
        self.text(canvas, title, x + 30, y + 46, 26, WHITE, 600)
        for i, (key, meaning) in enumerate(lines):
            self.text(canvas, key, x + 30, y + 88 + i * row, 18, GOLD, 600)
            self.text(canvas, meaning, x + 190, y + 88 + i * row, 18)
