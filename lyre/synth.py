"""Plucked-string synthesis.

Every note is rendered ahead of time as a sum of decaying partials with the
reverb already mixed in, so playing it later only costs an array copy.
"""

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from .music import frequency

NOTE_SECONDS = 4.5
REVERB_SECONDS = 1.8


@dataclass(frozen=True)
class Preset:
    name: str
    pluck_position: float  # where the string is plucked, 0..0.5 of its length
    rolloff: float  # how much faster than a real string the overtones fall off
    sustain: float  # seconds for a 220 Hz fundamental to fall by 60 dB
    damping: float  # how much faster high partials die
    inharmonicity: float = 0.0
    detune_cents: float = 0.0  # a second, slightly detuned string for shimmer
    noise: float = 0.0  # finger noise at the attack
    partials: tuple[tuple[float, float], ...] = ()  # explicit (ratio, level), for non-strings


PRESETS = (
    Preset("Harp", 0.38, 0.35, 5.0, 0.16, 0.00005, 1.5, 0.010),
    Preset("Nylon guitar", 0.22, 0.15, 3.6, 0.22, 0.00008, 0.0, 0.025),
    Preset("Steel guitar", 0.13, -0.35, 5.5, 0.09, 0.00015, 2.5, 0.030),
    Preset("Music box", 0.5, 0.0, 3.2, 0.9, partials=((1, 1.0), (2.0, 0.18), (4.1, 0.22), (6.27, 0.10))),
)


def _partials(preset: Preset, freq: float, rate: int):
    """Frequency ratios of the audible partials and their (soft, hard) levels."""
    if preset.partials:
        ratios, hard = np.array(preset.partials, dtype=float).T
        soft = np.where(ratios > 1, hard * 0.35, hard)
    else:
        k = np.arange(1, 65)
        ratios = k * np.sqrt(1 + preset.inharmonicity * k**2)
        hard = np.sin(np.pi * k * preset.pluck_position) / k ** (1.0 + preset.rolloff)
        soft = hard / k**0.9
    keep = (ratios * freq < min(14000, rate * 0.45)) & (np.abs(hard) > 1e-3)
    return ratios[keep], np.stack([soft, hard], axis=1)[keep]


def render_dry(midi: int, preset: Preset, rate: int) -> np.ndarray:
    """One note without reverb, as (soft, hard) rows. Hard is a forceful, brighter pluck."""
    freq = frequency(midi)
    length = int(NOTE_SECONDS * rate)
    out = np.zeros((2, length), dtype=np.float32)
    index = np.arange(length)
    time = (index / rate).astype(np.float32)
    base_t60 = preset.sustain * (220.0 / freq) ** 0.45
    detunes = (-preset.detune_cents / 2, preset.detune_cents / 2) if preset.detune_cents else (0.0,)

    for ratio, levels in zip(*_partials(preset, freq, rate)):
        t60 = base_t60 / (1 + preset.damping * (ratio - 1))
        n = min(length, int(t60 * 1.2 * rate))  # inaudible after that
        wave = np.zeros(n, dtype=np.float32)
        for cents in detunes:
            # float64 phase: float32 drifts out of tune over several seconds
            phase = 2 * np.pi * freq * ratio * 2 ** (cents / 1200) / rate * index[:n]
            wave += np.sin(phase).astype(np.float32)
        wave *= np.exp(-6.91 / t60 * time[:n]) / len(detunes)
        for row, level in zip(out, levels):
            row[:n] += np.float32(level) * wave

    if preset.noise:
        n = int(0.03 * rate)
        burst = np.random.default_rng(midi).standard_normal(n + 4)
        burst = np.convolve(burst, np.ones(5) / 5, "valid") * np.exp(-np.linspace(0, 7, n))
        for row, amount in zip(out, (4.0, 8.0)):
            row[:n] += preset.noise * amount * np.abs(row[: n * 4]).max() * burst

    for row, seconds in zip(out, (0.004, 0.0015)):
        attack = int(seconds * rate)
        row[:attack] *= np.linspace(0, 1, attack, dtype=np.float32)
        loudness = np.sqrt(np.mean(row[: int(0.25 * rate)] ** 2))
        # High notes sound louder at equal level, so turn them down a little.
        row *= float(0.11 / loudness * (262.0 / freq) ** 0.2)
    return out


class Reverb:
    """Small hall: decaying stereo noise applied by FFT convolution."""

    def __init__(self, rate: int, wet: float = 0.35):
        self.length = int(NOTE_SECONDS * rate)
        self.size = 2 ** int(np.ceil(np.log2(self.length + REVERB_SECONDS * rate)))
        rng = np.random.default_rng(7)
        n = int(REVERB_SECONDS * rate)
        noise = rng.standard_normal((n, 2))
        for _ in range(2):  # take the hiss off
            noise[1:] = 0.45 * noise[1:] + 0.55 * noise[:-1]
        noise *= np.exp(-6.91 * np.linspace(0, 1, n))[:, None]
        noise /= np.sqrt((noise**2).sum(axis=0))
        impulse = np.zeros((self.size, 2))
        pre_delay = int(0.015 * rate)
        impulse[pre_delay : pre_delay + n] = wet * noise
        impulse[0] += 1.0
        self.spectrum = np.fft.rfft(impulse, axis=0)
        fade = int(0.5 * rate)
        self.fade = np.ones((self.length, 1), dtype=np.float32)
        self.fade[-fade:, 0] = np.linspace(1, 0, fade)

    def __call__(self, mono: np.ndarray) -> np.ndarray:
        spectrum = np.fft.rfft(mono, self.size)[:, None] * self.spectrum
        wet = np.fft.irfft(spectrum, self.size, axis=0)[: self.length]
        return wet.astype(np.float32) * self.fade


class SampleBank:
    """Renders notes on background threads and caches them."""

    MAX_NOTES = 72  # about 3.5 MB each

    def __init__(self, rate: int):
        self.rate = rate
        self.reverb = Reverb(rate)
        self.pool = ThreadPoolExecutor(3, thread_name_prefix="synth")
        self.notes: dict[tuple[str, int], Future] = {}

    def _render(self, midi: int, preset: Preset) -> tuple[np.ndarray, np.ndarray]:
        soft, hard = map(self.reverb, render_dry(midi, preset, self.rate))
        return soft, hard

    def prepare(self, midis, preset: Preset) -> None:
        """Start rendering these notes; drop the oldest others if the cache is full."""
        for midi in dict.fromkeys(midis):
            key = (preset.name, midi)
            future = self.notes.pop(key, None) or self.pool.submit(self._render, midi, preset)
            self.notes[key] = future  # re-inserting marks it as recently used
        while len(self.notes) > self.MAX_NOTES:
            self.notes.pop(next(iter(self.notes))).cancel()

    def get(self, midi: int, preset: Preset) -> tuple[np.ndarray, np.ndarray] | None:
        """The (soft, hard) versions of a note, or None while it is still rendering."""
        future = self.notes.get((preset.name, midi))
        return future.result() if future and future.done() else None

    def progress(self, midis, preset: Preset) -> float:
        """How many of these notes are ready, 0..1."""
        ready = [self.get(midi, preset) is not None for midi in set(midis)]
        return sum(ready) / len(ready)

    def close(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)
