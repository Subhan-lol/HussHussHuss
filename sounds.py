"""Loads the "huss" hits and plays them, overlapping, through one audio stream."""
from __future__ import annotations

import random
import threading
import wave
from pathlib import Path

import numpy as np

try:
    import sounddevice as sd
except Exception:  # noqa: BLE001 - no sounddevice just means no sound
    sd = None

SOUNDS_DIR = Path(__file__).resolve().with_name("sounds")
SAMPLE_RATE = 44100
CHANNELS = 2
MAX_VOICES = 8


def load_wav(path: Path) -> np.ndarray:
    """16-bit PCM WAV -> float32 array of shape (frames, 2)."""
    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError(f"{path.name}: expected 16-bit PCM")
        if w.getframerate() != SAMPLE_RATE:
            raise ValueError(f"{path.name}: expected {SAMPLE_RATE} Hz")
        channels = w.getnchannels()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    data = data.astype(np.float32).reshape(-1, channels) / 32768.0
    if channels == 1:
        data = np.repeat(data, 2, axis=1)
    return np.ascontiguousarray(data[:, :2])


def open_fast_stream(callback):
    """An output stream with as little delay as Windows allows.

    The default Windows audio path (MME) adds ~90 ms before you hear anything;
    WASAPI on the same speakers adds ~20 ms. Elsewhere, use the default device.
    """
    attempts = []
    for index, api in enumerate(sd.query_hostapis()):
        if "WASAPI" in api["name"] and api["default_output_device"] >= 0:
            attempts.append((api["default_output_device"], sd.WasapiSettings(auto_convert=True)))
    attempts.append((None, None))
    error = None
    for device, extra in attempts:
        try:
            stream = sd.OutputStream(
                device=device,
                samplerate=SAMPLE_RATE,
                channels=CHANNELS,
                dtype="float32",
                latency="low",
                extra_settings=extra,
                callback=callback,
            )
            stream.start()
            return stream
        except Exception as exc:  # noqa: BLE001 - try the next way
            error = exc
    raise RuntimeError(error)


class SoundBoard:
    """Plays one random huss per swipe; several can ring at once."""

    def __init__(self, directory: Path = SOUNDS_DIR, volume: float = 0.9):
        self.hits = [load_wav(p) for p in sorted(directory.glob("huss_[0-9]*.wav"))]
        triple = directory / "huss_triple.wav"
        self.triple = load_wav(triple) if triple.exists() else None
        self.volume = volume
        self.muted = False
        self._voices: list[list] = []  # [samples, position]
        self._lock = threading.Lock()
        self._last = -1
        self._stream = None

        if not self.hits:
            print(f"No huss_*.wav files in {directory}: running silent")
            return
        if sd is None:
            print("sounddevice is not installed: running silent")
            return
        try:
            self._stream = open_fast_stream(self._mix)
            print(f"Audio delay {self._stream.latency * 1000:.0f} ms")
        except Exception as exc:  # noqa: BLE001
            print(f"No audio output ({exc}): running silent")
            self._stream = None

    def _mix(self, outdata, frames, _time, _status):
        outdata.fill(0)
        with self._lock:
            still_playing = []
            for voice in self._voices:
                samples, pos = voice
                chunk = samples[pos:pos + frames]
                outdata[:len(chunk)] += chunk
                voice[1] = pos + len(chunk)
                if voice[1] < len(samples):
                    still_playing.append(voice)
            self._voices = still_playing
        np.clip(outdata, -1.0, 1.0, out=outdata)

    def _play(self, samples: np.ndarray | None) -> None:
        if samples is None or self.muted or self._stream is None:
            return
        with self._lock:
            if len(self._voices) >= MAX_VOICES:
                self._voices.pop(0)
            self._voices.append([samples * self.volume, 0])

    def play_huss(self) -> None:
        """A random hit, never the same one twice in a row."""
        if not self.hits:
            return
        choices = [i for i in range(len(self.hits)) if i != self._last] or [0]
        self._last = random.choice(choices)
        self._play(self.hits[self._last])

    def play_triple(self) -> None:
        """Huss-huss-huss, for a full dab."""
        self._play(self.triple if self.triple is not None else (self.hits[0] if self.hits else None))

    def close(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
