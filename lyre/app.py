"""The application: connects camera, hands, instrument, sound and screen."""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from .audio import Mixer, Speaker
from .instruments import Guitar, Harp
from .music import NOTE_NAMES, SCALES, note_name
from .render import DIM, GOLD, RED, WHITE, Renderer
from .synth import PRESETS, SampleBank
from .tracking import Camera, HandDetector, HandTracker

WINDOW = "Lyre"
RECORDINGS = Path.cwd() / "recordings"
HARP_OCTAVE_START = 48  # C3
HELP = [
    ("Sweep", "Harp: move open fingertips across strings, faster is louder"),
    ("Pinch + pull", "Harp: grab a string, stretch it, let go"),
    ("Two fists", "Harp: silence all strings"),
    ("Left hand", "Guitar: 1-5 raised fingers pick the chord, fist mutes"),
    ("Right hand", "Guitar: strum with your index finger"),
    ("1 / 2", "Harp / Guitar"),
    ("I / S / K", "Next sound / scale / key"),
    ("- / +", "Fewer / more harp strings"),
    ("Space", "Silence"),
    ("R", "Start / stop recording to a WAV file"),
    ("H", "Show / hide this help"),
    ("Q or Esc", "Quit"),
]


class App:
    """Everything except the camera and window, so it can also run without them."""

    def __init__(self, mixer: Mixer, detector, aspect: float = 9 / 16, lookahead: float = 0.03):
        self.mixer = mixer
        self.detector = detector
        self.aspect = aspect
        self.tracker = HandTracker(lookahead)
        self.bank = SampleBank(mixer.rate)
        self.renderer = Renderer()
        self.mode = "Harp"
        self.preset_index = 0
        self.scale_index = 0
        self.key = 0
        self.string_count = 15
        self.show_help = False
        self.message, self.message_until = "", 0.0
        self.status = ""
        self.rebuild()

    @property
    def preset(self):
        return PRESETS[self.preset_index]

    @property
    def scale(self) -> str:
        return list(SCALES)[self.scale_index]

    def rebuild(self) -> None:
        if self.mode == "Harp":
            self.instrument = Harp(self.aspect, HARP_OCTAVE_START + self.key, self.scale, self.string_count)
        else:
            self.instrument = Guitar(self.aspect, self.key, self.scale)
        self.bank.prepare(self.instrument.pitches, self.preset)

    def say(self, message: str, now: float) -> None:
        self.message, self.message_until = message, now + 2.5

    def process(self, frame: np.ndarray, now: float) -> np.ndarray:
        """Handle one mirrored camera frame. Returns the picture to show."""
        hands = self.tracker.update(self.detector.detect(frame, now), now)
        result = self.instrument.update(hands, self.tracker, now)
        # Sound first, drawing afterwards: every millisecond of delay is audible.
        if result.damp:
            self.mixer.damp()
        for pluck in result.plucks:
            midi = self.instrument.strings[pluck.string].midi
            note = self.bank.get(midi, self.preset)
            if note is None:
                continue
            brightness = 0.75 * pluck.velocity + 0.25 * abs(2 * pluck.position - 1)  # brighter near the ends
            pan = 0.7 * (2 * float(pluck.point[0]) - 1)
            self.mixer.pluck(pluck.string, note, pluck.velocity, brightness, pan, pluck.delay)
            self.renderer.add_pluck(pluck, midi, now)
        return self._draw(frame, hands, now)

    def _draw(self, frame: np.ndarray, hands, now: float) -> np.ndarray:
        instrument, text = self.instrument, self.renderer.text
        canvas = self.renderer.draw(frame, instrument.strings, instrument.spacing, hands, now)
        height, width = canvas.shape[:2]
        unit = width / 1280
        small, normal = max(int(15 * unit), 11), max(int(20 * unit), 13)
        if self.mode == "Harp":
            for string in instrument.strings:
                active = now - string.plucked_at < 0.6 and string.energy > 0
                text(canvas, note_name(string.midi), string.end[0] * width, string.end[1] * width + 24 * unit,
                     small, WHITE if active else DIM, anchor=0.5)
        else:
            for i, (name, _) in enumerate(instrument.chords):
                chosen = i == instrument.chord
                text(canvas, f"{i + 1}  {name}", 24 * unit, (130 + 34 * i) * unit, normal,
                     GOLD if chosen else DIM, 700 if chosen else 400)
            text(canvas, "Muted" if instrument.muted else instrument.label,
                 instrument.STRUM_RIGHT * width, instrument.strings[0].start[1] * width - 30 * unit,
                 int(46 * unit), WHITE, 700, anchor=1)

        details = f"{self.preset.name} sound   |   {NOTE_NAMES[self.key]} {self.scale.lower()}"
        text(canvas, instrument.name, 24 * unit, 40 * unit, int(30 * unit), WHITE, 700)
        text(canvas, details, 24 * unit, 66 * unit, small, DIM)
        text(canvas, f"{instrument.hint}  |  H: help", width / 2, height - 18 * unit, small, DIM, anchor=0.5)
        if self.status:
            text(canvas, self.status, width - 24 * unit, 34 * unit, small, DIM, anchor=1)
        if self.mixer.recording is not None:
            cv2.circle(canvas, (int(width - 34 * unit), int(58 * unit)), int(7 * unit), RED, -1, cv2.LINE_AA)
            text(canvas, "Recording", width - 50 * unit, 64 * unit, small, WHITE, anchor=1)

        ready = self.bank.progress(instrument.pitches, self.preset)
        message = f"Preparing sounds {ready:.0%}" if ready < 1 else self.message if now < self.message_until else ""
        if message:
            text(canvas, message, width / 2, 44 * unit, normal, GOLD, 600, anchor=0.5)
        if self.show_help:
            self.renderer.panel(canvas, HELP, "How to play")
        return canvas

    def press(self, key: int, now: float) -> bool:
        """Handle a key press. Returns False to quit."""
        char = chr(key).lower() if 0 < key < 128 else ""
        if char in ("q", "\x1b"):
            return False
        if char in ("1", "2"):
            self.mode = {"1": "Harp", "2": "Guitar"}[char]
            if self.mode == "Guitar" and self.preset.name == "Harp":
                self.preset_index = 1
            elif self.mode == "Harp":
                self.preset_index = 0
            self.mixer.damp()
            self.rebuild()
        elif char == "i":
            self.preset_index = (self.preset_index + 1) % len(PRESETS)
            self.bank.prepare(self.instrument.pitches, self.preset)
        elif char == "s":
            self.scale_index = (self.scale_index + 1) % len(SCALES)
            self.rebuild()
        elif char == "k":
            self.key = (self.key + 1) % 12
            self.rebuild()
        elif char in ("-", "+", "=") and self.mode == "Harp":
            self.string_count = int(np.clip(self.string_count + (-1 if char == "-" else 1), 5, 24))
            self.rebuild()
        elif char == " ":
            self.mixer.damp()
        elif char == "h":
            self.show_help = not self.show_help
        elif char == "r":
            self.toggle_recording(now)
        return True

    def toggle_recording(self, now: float) -> None:
        if self.mixer.recording is None:
            self.mixer.start_recording()
        elif path := self.mixer.stop_recording(RECORDINGS):
            print(f"Saved {path}")
            self.say(f"Saved {path.name}", now)

    def close(self) -> None:
        if self.mixer.recording is not None:
            self.toggle_recording(0.0)
        self.bank.close()
        self.detector.close()


def run(camera_index: int, audio_device: int | None, lookahead: float, seconds: float | None = None) -> dict:
    """Play until the user quits (or for `seconds`). Returns timing statistics."""
    print("Starting camera, hand tracking and sound...")
    camera = Camera(camera_index)
    speaker = app = None
    work_times, frames = [], 0
    try:
        first = camera.read(timeout=10)
        if first is None:
            raise RuntimeError("The camera opened but sent no picture. Is another app using it?")
        height, width = first[0].shape[:2]
        speaker = Speaker(audio_device)
        mixer = Mixer(speaker.rate)
        app = App(mixer, HandDetector(), height / width, lookahead)
        speaker.start(mixer)
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(WINDOW, 1280, round(1280 * height / width))

        started = last_status = time.perf_counter()
        status_frames = 0
        while seconds is None or time.perf_counter() - started < seconds:
            latest = camera.read(timeout=0.5)
            if latest is not None:
                frame, captured = latest
                picture = app.process(cv2.flip(frame, 1), captured)
                cv2.imshow(WINDOW, picture)
                work_times.append(time.perf_counter() - captured)
                frames += 1
                status_frames += 1
            key = cv2.waitKey(1)
            now = time.perf_counter()
            if now - last_status > 1:
                app.status = f"{status_frames / (now - last_status):.0f} fps"
                last_status, status_frames = now, 0
            if key != -1 and not app.press(key & 0xFF, now):
                break
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
        elapsed = time.perf_counter() - started
        return {
            "fps": frames / elapsed,
            "work_ms": float(np.median(work_times) * 1000) if work_times else 0.0,
            "work_ms_p95": float(np.percentile(work_times, 95) * 1000) if work_times else 0.0,
            "audio_latency_ms": speaker.latency * 1000,
            "audio_dropouts": speaker.underflows,
        }
    finally:
        camera.close()
        if speaker:
            speaker.close()
        if app:
            app.close()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(prog="lyre", description="Play strings in the air with your hands.")
    parser.add_argument("--camera", type=int, default=0, help="camera number (default 0)")
    parser.add_argument("--audio-device", type=int, help="output device number, see --list-audio")
    parser.add_argument("--list-audio", action="store_true", help="list sound devices and exit")
    parser.add_argument("--lookahead", type=float, default=30, metavar="MS",
                        help="how far ahead to predict your fingers, to hide camera delay (default 30)")
    parser.add_argument("--seconds", type=float, help="quit by itself after this long")
    args = parser.parse_args()
    if args.list_audio:
        import sounddevice

        print(sounddevice.query_devices())
        return
    try:
        stats = run(args.camera, args.audio_device, args.lookahead / 1000, args.seconds)
    except RuntimeError as error:
        raise SystemExit(f"Error: {error}")
    print("  ".join(f"{name}={value:.1f}" for name, value in stats.items()))
