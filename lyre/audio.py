"""Real-time mixer and sound-card output."""

import time
import wave
from collections import deque
from pathlib import Path

import numpy as np

MAX_VOICES = 40
REPLUCK_RELEASE = 0.06
DAMP_RELEASE = 0.25


class _Voice:
    __slots__ = ("key", "soft", "hard", "position", "delay", "soft_gain", "hard_gain", "release", "level")

    def __init__(self, key, soft, hard, soft_gain, hard_gain, delay):
        self.key = key
        self.soft = soft
        self.hard = hard
        self.soft_gain = soft_gain  # per-channel gains
        self.hard_gain = hard_gain
        self.delay = delay  # frames to wait before starting
        self.position = 0
        self.level = 1.0
        self.release = 0.0  # level lost per frame once the voice is let go


class Mixer:
    """Mixes notes into blocks. Other threads only talk to it through a queue."""

    def __init__(self, rate: int, volume: float = 0.8):
        self.rate = rate
        self.volume = volume
        self.voices: list[_Voice] = []
        self.commands: deque = deque()
        self.recording: list[np.ndarray] | None = None

    def pluck(self, key, note, velocity: float, brightness: float, pan: float = 0.0, delay: float = 0.0) -> None:
        """Play a (soft, hard) note. `pan` is -1..1, `delay` in seconds."""
        angle = (pan + 1) * np.pi / 4
        stereo = np.array([np.cos(angle), np.sin(angle)], dtype=np.float32) * np.sqrt(2)
        stereo *= self.volume * velocity
        bright = float(np.clip(brightness, 0, 1))
        voice = _Voice(key, *note, stereo * (1 - bright), stereo * bright, int(delay * self.rate))
        self.commands.append(("pluck", voice))

    def damp(self) -> None:
        self.commands.append(("damp", None))

    def _release(self, voice: _Voice, seconds: float) -> None:
        voice.release = max(voice.release, 1.0 / (seconds * self.rate))

    def _run_commands(self) -> None:
        while self.commands:
            command, voice = self.commands.popleft()
            if command == "damp":
                self.voices = [v for v in self.voices if v.position > 0]
                for v in self.voices:
                    self._release(v, DAMP_RELEASE)
                continue
            for v in self.voices:
                if v.key == voice.key:
                    self._release(v, REPLUCK_RELEASE)
            self.voices.append(voice)
        if len(self.voices) > MAX_VOICES:
            del self.voices[: len(self.voices) - MAX_VOICES]

    def render(self, frames: int) -> np.ndarray:
        self._run_commands()
        out = np.zeros((frames, 2), dtype=np.float32)
        alive = []
        for v in self.voices:
            if v.delay >= frames:
                v.delay -= frames
                alive.append(v)
                continue
            start, v.delay = v.delay, 0
            end = min(v.position + frames - start, len(v.soft))
            count = end - v.position
            block = v.soft[v.position : end] * v.soft_gain + v.hard[v.position : end] * v.hard_gain
            if v.release:
                ramp = v.level - v.release * np.arange(count, dtype=np.float32)
                block *= np.maximum(ramp, 0)[:, None]
                v.level -= v.release * count
            out[start : start + count] += block
            v.position = end
            if end < len(v.soft) and v.level > 0:
                alive.append(v)
        self.voices = alive
        np.tanh(out, out=out)  # soft limiter: many loud strings saturate instead of clipping
        recording = self.recording
        if recording is not None:
            recording.append(out.copy())
        return out

    def start_recording(self) -> None:
        self.recording = []

    def stop_recording(self, folder: Path) -> Path | None:
        blocks, self.recording = self.recording, None
        if not blocks:
            return None
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / time.strftime("lyre-%Y%m%d-%H%M%S.wav")
        with wave.open(str(path), "wb") as file:
            file.setnchannels(2)
            file.setsampwidth(2)
            file.setframerate(self.rate)
            file.writeframes((np.concatenate(blocks) * 32767).astype("<i2").tobytes())
        return path


class Speaker:
    """Plays a mixer through the sound card with as little delay as possible."""

    def __init__(self, device: int | None = None):
        import sounddevice as sd

        self.sd = sd
        self.underflows = 0
        self.mixer: Mixer | None = None
        if device is None:
            device = self._default_device()
        self.rate = int(sd.query_devices(device, "output")["default_samplerate"])
        self.stream = sd.OutputStream(
            device=device, samplerate=self.rate, channels=2, dtype="float32",
            latency="low", callback=self._callback,
        )

    def _default_device(self) -> int:
        # On Windows the overall default is the old MME driver, which adds
        # about 100 ms. WASAPI reaches the same speakers far sooner.
        for api in self.sd.query_hostapis():
            if "WASAPI" in api["name"] and api["default_output_device"] >= 0:
                return api["default_output_device"]
        return self.sd.default.device[1]

    def _callback(self, out, frames, _time, status) -> None:
        if status.output_underflow:
            self.underflows += 1
        out[:] = self.mixer.render(frames)

    def start(self, mixer: Mixer) -> None:
        self.mixer = mixer
        self.stream.start()

    @property
    def latency(self) -> float:
        return self.stream.latency

    def close(self) -> None:
        self.stream.close()
