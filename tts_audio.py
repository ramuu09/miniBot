"""Source-filter style pure-NumPy audio synthesizer for the TTS minibot swarm."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from model import WeightDict, forward_sigmoid


def _predict_formants(
    formant_bot: WeightDict | None,
    char_type_flag: float,
    pitch_norm: float,
) -> tuple[float, float]:
    """Return (F1_hz, F2_hz) using the vowel_formant specialist or a sensible default."""
    if formant_bot is not None:
        inp = np.array([[char_type_flag, pitch_norm]], dtype=np.float64)
        out = forward_sigmoid(formant_bot, inp).ravel()
        f1_norm, f2_norm = float(out[0]), float(out[1])
    else:
        f1_norm = 0.25 + 0.35 * (1.0 - pitch_norm)
        f2_norm = 0.20 + 0.65 * pitch_norm
    f1_hz = 300.0 + f1_norm * (850.0 - 300.0)
    f2_hz = 900.0 + f2_norm * (2400.0 - 900.0)
    return f1_hz, f2_hz


def _predict_noise_amount(
    noise_bot: WeightDict | None,
    char_type_flag: float,
) -> float:
    """Return consonant noise mixing amount in [0, 1]."""
    if noise_bot is not None:
        inp = np.array([[char_type_flag, 1.0 - char_type_flag]], dtype=np.float64)
        return float(np.clip(forward_sigmoid(noise_bot, inp).ravel()[0], 0.0, 1.0))
    return 0.04 if char_type_flag >= 0.5 else 0.80


def _formant_envelope(freq_hz: float, f1_hz: float, f2_hz: float) -> float:
    """Simple dual-Gaussian formant gain shaping a harmonic frequency."""
    bw1 = 180.0
    bw2 = 320.0
    g1 = np.exp(-0.5 * ((freq_hz - f1_hz) / bw1) ** 2)
    g2 = np.exp(-0.5 * ((freq_hz - f2_hz) / bw2) ** 2)
    return float(0.25 + g1 + 0.7 * g2)


def _attack_decay_envelope(
    num_samples: int,
    sample_rate: int,
    is_vowel: bool,
) -> np.ndarray:
    """Fast-attack, slow-decay amplitude envelope."""
    if num_samples <= 0:
        return np.zeros(0, dtype=np.float64)

    attack_samples = max(1, min(num_samples // 2, int(round((0.012 if is_vowel else 0.008) * sample_rate))))
    decay_samples = num_samples - attack_samples

    attack = np.linspace(0.0, 1.0, attack_samples, dtype=np.float64)
    if decay_samples > 0:
        decay_rate = 2.6 if is_vowel else 4.2
        decay = np.exp(-decay_rate * np.linspace(0.0, 1.0, decay_samples, dtype=np.float64))
        # Ensure clean zero ending to avoid clicks.
        tail = min(decay_samples, max(1, int(0.008 * sample_rate)))
        decay[-tail:] *= np.linspace(1.0, 0.0, tail, dtype=np.float64)
        env = np.concatenate([attack, decay])
    else:
        env = attack
    return env


def _filtered_noise(num_samples: int, is_vowel: bool, rng: np.random.Generator) -> np.ndarray:
    """Generate lightly shaped noise (soft low-pass for breathiness, sharper for consonants)."""
    white = rng.normal(0.0, 1.0, size=num_samples)
    if num_samples < 3:
        return white
    if is_vowel:
        kernel = np.array([0.25, 0.5, 0.25], dtype=np.float64)
        shaped = np.convolve(white, kernel, mode="same")
    else:
        # High-frequency emphasis for fricative/plosive consonant texture.
        shaped = np.diff(white, prepend=0.0)
    peak = float(np.max(np.abs(shaped)))
    if peak > 1e-8:
        shaped /= peak
    return shaped


def sequence_to_audio(
    sequence: list[dict[str, object]],
    sample_rate: int = 8000,
    gap_seconds: float = 0.02,
    min_freq: float = 120.0,
    max_freq: float = 280.0,
    min_duration: float = 0.06,
    max_duration: float = 0.28,
    amplitude: float = 0.65,
    formant_bot: WeightDict | None = None,
    noise_bot: WeightDict | None = None,
    seed: int = 0,
) -> np.ndarray:
    """Synthesize a voice-like 1-D float32 audio array using a simple source-filter model.

    - Vowels: sum of 3 harmonics shaped by (F1, F2) formant frequencies + fast-attack/slow-decay envelope.
    - Consonants: mixes in filtered noise controlled by consonant_noise.
    """
    rng = np.random.default_rng(seed)
    segments: list[np.ndarray] = []
    gap_samples = max(0, int(round(gap_seconds * sample_rate)))
    gap = np.zeros(gap_samples, dtype=np.float32)

    for idx, item in enumerate(sequence):
        dur_norm = float(np.clip(float(item["duration"]), 0.0, 1.0))
        pitch_norm = float(np.clip(float(item["pitch"]), 0.0, 1.0))
        is_vowel = item.get("char_type") == "vowel"
        char_type_flag = 1.0 if is_vowel else 0.0

        duration_sec = min_duration + dur_norm * (max_duration - min_duration)
        f0 = min_freq + pitch_norm * (max_freq - min_freq)
        f1_hz, f2_hz = _predict_formants(formant_bot, char_type_flag, pitch_norm)
        noise_amt = _predict_noise_amount(noise_bot, char_type_flag)

        num_samples = max(1, int(round(duration_sec * sample_rate)))
        t = np.arange(num_samples, dtype=np.float64) / float(sample_rate)

        # Voiced harmonic source shaped by F1/F2 formants (3 harmonics).
        voiced = np.zeros(num_samples, dtype=np.float64)
        for harmonic in (1, 2, 3):
            hf = harmonic * f0
            gain = _formant_envelope(hf, f1_hz, f2_hz) / float(harmonic)
            voiced += gain * np.sin(2.0 * np.pi * hf * t)
        voiced_peak = float(np.max(np.abs(voiced)))
        if voiced_peak > 1e-8:
            voiced /= voiced_peak

        noise = _filtered_noise(num_samples, is_vowel=is_vowel, rng=rng)
        if is_vowel:
            signal = (1.0 - 0.5 * noise_amt) * voiced + (0.25 * noise_amt) * noise
        else:
            signal = (1.0 - noise_amt) * 0.4 * voiced + noise_amt * noise

        env = _attack_decay_envelope(num_samples, sample_rate, is_vowel=is_vowel)
        tone = amplitude * signal * env

        segments.append(tone.astype(np.float32))
        if idx < len(sequence) - 1 and gap_samples > 0:
            segments.append(gap)

    if not segments:
        return np.zeros(0, dtype=np.float32)

    audio = np.concatenate(segments)
    peak = float(np.max(np.abs(audio)))
    if peak > 0.99:
        audio = audio * (0.95 / peak)
    return audio.astype(np.float32)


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
