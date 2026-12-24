"""Webcam capture, hand detection, and turning landmarks into steady hands.

Positions are in "widths": x runs 0..1 across the mirrored picture and y uses
the same scale (0..0.5625 for a 16:9 camera), so distances are the same in
every direction.
"""

import sys
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"

WRIST, THUMB_TIP, INDEX_TIP, PINKY_KNUCKLE = 0, 4, 8, 17
FINGERTIPS = (4, 8, 12, 16, 20)
KNUCKLES = (5, 9, 13, 17)  # index..pinky

KEEP_LOST_HAND = 0.2  # seconds; fast, blurry moves often drop a frame or two
SAME_HAND_DISTANCE = 0.3


class Camera:
    """Reads frames on its own thread so that we always get the newest one."""

    def __init__(self, index: int, width: int = 1280, height: int = 720):
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        self.capture = cv2.VideoCapture(index, backend)
        self.capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*"MJPG"))
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.capture.set(cv2.CAP_PROP_FPS, 30)
        if not self.capture.isOpened():
            raise RuntimeError(f"Could not open camera {index}. Is another app using it?")
        self.ready = threading.Condition()
        self.latest: tuple[np.ndarray, float] | None = None
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        while self.running:
            ok, frame = self.capture.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self.ready:
                self.latest = (frame, time.perf_counter())
                self.ready.notify()

    def read(self, timeout: float) -> tuple[np.ndarray, float] | None:
        """The newest unseen frame and its time, or None if none arrived."""
        with self.ready:
            self.ready.wait_for(lambda: self.latest is not None, timeout)
            latest, self.latest = self.latest, None
            return latest

    def close(self) -> None:
        self.running = False
        self.thread.join(timeout=2)
        self.capture.release()


def ensure_model() -> Path:
    if not MODEL_PATH.exists():
        print("Downloading the hand tracking model (8 MB)...")
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        partial = MODEL_PATH.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, partial)
        partial.replace(MODEL_PATH)
    return MODEL_PATH


class HandDetector:
    """MediaPipe hand landmarks: 21 points per hand, up to two hands."""

    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self.mp = mp
        self.landmarker = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                # Passing the bytes avoids trouble with non-ASCII Windows paths.
                base_options=BaseOptions(model_asset_buffer=ensure_model().read_bytes()),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=2,
                # The default of 0.5 misses some clear hands, and lowering it this far
                # added no false hands in tests.
                min_hand_detection_confidence=0.35,
                min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.4,
            )
        )
        self.last_ms = -1

    def detect(self, frame: np.ndarray, now: float) -> list[tuple[np.ndarray, np.ndarray]]:
        """(points in widths, 3D points in metres) for each hand in a mirrored BGR frame."""
        height, width = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.last_ms = max(self.last_ms + 1, int(now * 1000))  # must always increase
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        result = self.landmarker.detect_for_video(image, self.last_ms)
        return [
            (
                np.array([(p.x, p.y * height / width) for p in points]),
                np.array([(p.x, p.y, p.z) for p in world]),
            )
            for points, world in zip(result.hand_landmarks, result.hand_world_landmarks)
        ]

    def close(self) -> None:
        self.landmarker.close()


class OneEuroFilter:
    """Smooths heavily when still and barely at all when moving fast (the 1-euro filter)."""

    def __init__(self, value: np.ndarray, min_cutoff: float = 1.5, beta: float = 25.0, speed_cutoff: float = 10.0):
        self.value = value
        self.velocity = np.zeros_like(value)
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.speed_cutoff = speed_cutoff

    @staticmethod
    def _alpha(cutoff, dt: float):
        return 1.0 / (1.0 + 1.0 / (2 * np.pi * cutoff * dt))

    def update(self, value: np.ndarray, dt: float) -> np.ndarray:
        velocity = (value - self.value) / dt
        self.velocity = self.velocity + self._alpha(self.speed_cutoff, dt) * (velocity - self.velocity)
        speed = np.linalg.norm(self.velocity, axis=-1, keepdims=True)
        alpha = self._alpha(self.min_cutoff + self.beta * speed, dt)
        self.value = self.value + alpha * (value - self.value)
        return self.value


def finger_reach(world: np.ndarray) -> np.ndarray:
    """Tip-to-wrist over middle-joint-to-wrist distance for index..pinky.

    On real hands extended fingers measure about 1.2 to 1.6 and folded ones
    0.65 to 1.0. How straight the finger is separates the two far less clearly.
    """
    distance = np.linalg.norm(world - world[WRIST], axis=1)
    return np.array([distance[k + 3] / max(distance[k + 1], 1e-6) for k in KNUCKLES])


@dataclass(eq=False)
class Hand:
    """One tracked hand at one moment."""

    id: int
    points: np.ndarray  # (21, 2) smoothed positions
    aim: np.ndarray  # (21, 2) where the points will be once the sound is heard
    previous_aim: np.ndarray
    velocity: np.ndarray  # (21, 2) widths per second
    dt: float  # seconds since the previous sighting
    extended: np.ndarray  # thumb..pinky
    pinching: bool
    closing: bool  # thumb and index tips are close, so a pinch is likely starting or ending

    @property
    def fist(self) -> bool:
        return not self.pinching and not self.extended[1:].any()

    @property
    def pinch_point(self) -> np.ndarray:
        return (self.points[THUMB_TIP] + self.points[INDEX_TIP]) / 2

    @property
    def center(self) -> np.ndarray:
        return self.points[[WRIST, 5, 17]].mean(axis=0)


class _Track:
    def __init__(self, hand_id: int, points: np.ndarray, now: float):
        self.id = hand_id
        self.filter = OneEuroFilter(points)
        self.aim = points
        self.seen = now
        self.extended = np.zeros(5, dtype=bool)
        self.pinching = False

    def expected(self, now: float) -> np.ndarray:
        return self.filter.value + self.filter.velocity * (now - self.seen)

    def update(self, points: np.ndarray, world: np.ndarray, now: float, lookahead: float) -> Hand:
        dt = now - self.seen
        if dt > 0:
            self.filter.update(points, dt)
        self.seen = now
        smooth, velocity = self.filter.value, self.filter.velocity
        # Predict only real movement: doing it to a resting hand amplifies jitter.
        speed = np.linalg.norm(velocity, axis=1, keepdims=True)
        confidence = np.clip((speed - 0.1) / 0.3, 0, 1)
        previous_aim, self.aim = self.aim, smooth + velocity * lookahead * confidence

        # Each state has two thresholds so that it does not flicker.
        palm = max(np.linalg.norm(world[9] - world[WRIST]), 1e-6)
        thumb_reach = np.linalg.norm(world[THUMB_TIP] - world[PINKY_KNUCKLE]) / palm
        measures = np.concatenate([[thumb_reach], finger_reach(world)])
        on, off = np.array([1.15] + [1.16] * 4), np.array([1.0] + [1.06] * 4)
        self.extended = np.where(self.extended, measures > off, measures > on)

        # In a pinch the thumb is at the index fingertip. In a fist or a relaxed
        # hand it can be just as close, but then it is nearer to the other joints.
        to_index = np.linalg.norm(world[THUMB_TIP] - world[6:9], axis=1) / palm
        at_tip = to_index.argmin() == 2
        gap = to_index[2]
        self.pinching = bool(gap < 0.45 if self.pinching else gap < 0.30 and at_tip)
        closing = bool(self.pinching or (gap < 0.5 and at_tip))
        return Hand(
            self.id, smooth, self.aim, previous_aim, velocity,
            max(dt, 1e-3), self.extended, self.pinching, closing,
        )


class HandTracker:
    """Follows hands from frame to frame and smooths them."""

    def __init__(self, lookahead: float = 0.03):
        self.lookahead = lookahead
        self.tracks: list[_Track] = []
        self.next_id = 0

    def update(self, detections: list[tuple[np.ndarray, np.ndarray]], now: float) -> list[Hand]:
        self.tracks = [t for t in self.tracks if now - t.seen <= KEEP_LOST_HAND]
        palms = [WRIST, 9]
        pairs = sorted(
            (float(np.linalg.norm((points - track.expected(now))[palms].mean(axis=0))), i, j)
            for i, (points, _) in enumerate(detections)
            for j, track in enumerate(self.tracks)
        )
        matches: dict[int, _Track] = {}
        used: set[int] = set()
        for distance, i, j in pairs:
            if distance < SAME_HAND_DISTANCE and i not in matches and j not in used:
                matches[i] = self.tracks[j]
                used.add(j)
        hands = []
        for i, (points, world) in enumerate(detections):
            track = matches.get(i)
            if track is None:
                track = _Track(self.next_id, points, now)
                self.next_id += 1
                self.tracks.append(track)
            hands.append(track.update(points, world, now, self.lookahead))
        return hands

    def is_alive(self, hand_id: int) -> bool:
        return any(track.id == hand_id for track in self.tracks)
