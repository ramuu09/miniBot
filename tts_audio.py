"""Simple pure-NumPy sine-wave audio synthesizer for the TTS minibot swarm."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np


def sequence_to_audio(
    sequence: list[dict[str, object]],
    sample_rate: int = 8000,
    gap_seconds: float = 0.02,
    min_freq: float = 220.0,
    max_freq: float = 660.0,
    min_duration: float = 0.06,
    max_duration: float = 0.28,
    amplitude: float = 0.5,
) -> np.ndarray:
    """Convert a list of {char, duration, pitch} dicts into a 1-D float32 audio array."""
    segments: list[np.ndarray] = []
    gap_samples = max(0, int(round(gap_seconds * sample_rate)))
    gap = np.zeros(gap_samples, dtype=np.float32)

    for idx, item in enumerate(sequence):
        dur_norm = float(np.clip(float(item["duration"]), 0.0, 1.0))
        pitch_norm = float(np.clip(float(item["pitch"]), 0.0, 1.0))

        duration_sec = min_duration + dur_norm * (max_duration - min_duration)
        freq_hz = min_freq + pitch_norm * (max_freq - min_freq)

        num_samples = max(1, int(round(duration_sec * sample_rate)))
        t = np.arange(num_samples, dtype=np.float64) / float(sample_rate)
        tone = amplitude * np.sin(2.0 * np.pi * freq_hz * t)

        # Apply a short linear fade-in/out to prevent clicks at tone boundaries.
        fade_len = min(num_samples // 2, int(0.01 * sample_rate))
        if fade_len > 0:
            fade = np.linspace(0.0, 1.0, fade_len, dtype=np.float64)
            tone[:fade_len] *= fade
            tone[-fade_len:] *= fade[::-1]

        segments.append(tone.astype(np.float32))
        if idx < len(sequence) - 1 and gap_samples > 0:
            segments.append(gap)

    if not segments:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(segments)


def save_wav(
    audio: np.ndarray,
    path: str | Path,
    sample_rate: int = 8000,
) -> Path:
    """Save a 1-D audio array in [-1, 1] as a mono 16-bit PCM .wav file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    clipped = np.clip(np.asarray(audio, dtype=np.float32).ravel(), -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype("<i2")

    with wave.open(str(out_path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(int(sample_rate))
        wav_file.writeframes(pcm16.tobytes())

    return out_path
