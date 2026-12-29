"""Source-filter pure-NumPy voice synthesizer for the TTS minibot swarm.

Uses a glottal-style sawtooth pulse train + decaying harmonics for voiced sounds,
two parallel biquad formant resonators driven by the vowel_formant specialist,
band-limited noise bursts driven by the consonant_noise specialist, and a
per-phoneme attack/decay envelope.
"""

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


def _biquad_bandpass(
    signal: np.ndarray,
    center_hz: float,
    bandwidth_hz: float,
    sample_rate: int,
) -> np.ndarray:
    """Apply a simple second-order biquad bandpass resonator (pure NumPy)."""
    nyquist = 0.45 * float(sample_rate)
    fc = float(np.clip(center_hz, 60.0, nyquist))
    bw = max(20.0, float(bandwidth_hz))
    q = max(0.5, fc / bw)

    omega = 2.0 * np.pi * fc / float(sample_rate)
    sin_w = float(np.sin(omega))
    cos_w = float(np.cos(omega))
    alpha = sin_w / (2.0 * q)

    b0 = alpha
    b1 = 0.0
    b2 = -alpha
    a0 = 1.0 + alpha
    a1 = -2.0 * cos_w
    a2 = 1.0 - alpha

    b0 /= a0
    b1 /= a0
    b2 /= a0
    a1 /= a0
    a2 /= a0

    out = np.zeros_like(signal, dtype=np.float64)
    x1 = x2 = 0.0
    y1 = y2 = 0.0
    for i in range(signal.size):
        x0 = float(signal[i])
        y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        out[i] = y0
        x2, x1 = x1, x0
        y2, y1 = y1, y0
    return out


def _one_pole_lowpass(signal: np.ndarray, cutoff_hz: float, sample_rate: int) -> np.ndarray:
    """Gentle one-pole low-pass filter to soften a raw sawtooth into a glottal pulse."""
    dt = 1.0 / float(sample_rate)
    rc = 1.0 / (2.0 * np.pi * max(40.0, float(cutoff_hz)))
    alpha = dt / (rc + dt)

    out = np.zeros_like(signal, dtype=np.float64)
    prev = 0.0
    for i in range(signal.size):
        prev = prev + alpha * (float(signal[i]) - prev)
        out[i] = prev
    return out


def _glottal_source(
    num_samples: int,
    f0: float,
    sample_rate: int,
    num_harmonics: int = 8,
) -> np.ndarray:
    """Generate a rough glottal-style voiced source: low-passed sawtooth + 8 decaying harmonics."""
    t = np.arange(num_samples, dtype=np.float64) / float(sample_rate)
    phase = (f0 * t) % 1.0
    saw = 2.0 * phase - 1.0
    glottal_pulse = _one_pole_lowpass(saw, cutoff_hz=min(1800.0, 6.0 * f0), sample_rate=sample_rate)

    harmonics = np.zeros(num_samples, dtype=np.float64)
    nyquist = 0.48 * float(sample_rate)
    for k in range(1, num_harmonics + 1):
        hf = k * f0
        if hf >= nyquist:
            break
        amp = 1.0 / (float(k) ** 1.15)
        harmonics += amp * np.sin(2.0 * np.pi * hf * t)

    source = 0.55 * glottal_pulse + 0.45 * harmonics
    peak = float(np.max(np.abs(source)))
    if peak > 1e-8:
        source /= peak
    return source


def _consonant_noise_burst(
    num_samples: int,
    sample_rate: int,
    noise_amt: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate band-limited noise shaped with a short consonant burst envelope."""
    white = rng.normal(0.0, 1.0, size=num_samples)
    band = _biquad_bandpass(white, center_hz=2400.0, bandwidth_hz=1600.0, sample_rate=sample_rate)
    peak = float(np.max(np.abs(band)))
    if peak > 1e-8:
        band /= peak

    # Short burst envelope: fast attack and crisp exponential decay.
    t_norm = np.linspace(0.0, 1.0, num_samples, dtype=np.float64)
    burst_env = np.minimum(1.0, t_norm / 0.12) * np.exp(-3.8 * t_norm)
    return noise_amt * band * burst_env


def _phoneme_envelope(
    num_samples: int,
    sample_rate: int,
    duration_sec: float,
    is_vowel: bool,
) -> np.ndarray:
    """Gentle per-phoneme amplitude envelope (~10 ms attack, duration-based decay)."""
    if num_samples <= 0:
        return np.zeros(0, dtype=np.float64)

    attack_samples = max(1, min(num_samples // 2, int(round(0.010 * sample_rate))))
    decay_samples = num_samples - attack_samples

    attack = np.linspace(0.0, 1.0, attack_samples, dtype=np.float64)
    if decay_samples > 0:
        # Longer phonemes decay more gently; shorter phonemes decay faster.
        decay_rate = float(np.clip(0.55 / max(0.06, duration_sec), 1.6, 5.0))
        if not is_vowel:
            decay_rate *= 1.25
        decay = np.exp(-decay_rate * np.linspace(0.0, 1.0, decay_samples, dtype=np.float64))
        tail = min(decay_samples, max(1, int(0.008 * sample_rate)))
        decay[-tail:] *= np.linspace(1.0, 0.0, tail, dtype=np.float64)
        return np.concatenate([attack, decay])
    return attack


def sequence_to_audio(
    sequence: list[dict[str, object]],
    sample_rate: int = 16000,
    gap_seconds: float = 0.02,
    min_freq: float = 120.0,
    max_freq: float = 280.0,
    min_duration: float = 0.06,
    max_duration: float = 0.28,
    amplitude: float = 0.72,
    formant_bot: WeightDict | None = None,
    noise_bot: WeightDict | None = None,
    seed: int = 0,
) -> np.ndarray:
    """Synthesize a rough voice-like 1-D float32 audio array from a TTS sequence.

    - Vowels: glottal pulse train + 8 decaying harmonics through two biquad formant resonators (F1, F2).
    - Consonants: band-limited noise burst modulated by consonant_noise + subtle voiced bed.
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
        source = _glottal_source(num_samples, f0=f0, sample_rate=sample_rate, num_harmonics=8)

        # Two parallel biquad formant resonators (F1, F2).
        f1_res = _biquad_bandpass(source, center_hz=f1_hz, bandwidth_hz=110.0, sample_rate=sample_rate)
        f2_res = _biquad_bandpass(source, center_hz=f2_hz, bandwidth_hz=160.0, sample_rate=sample_rate)
        voiced = 0.65 * f1_res + 0.55 * f2_res + 0.15 * source
        voiced_peak = float(np.max(np.abs(voiced)))
        if voiced_peak > 1e-8:
            voiced /= voiced_peak

        noise_burst = _consonant_noise_burst(num_samples, sample_rate, noise_amt=noise_amt, rng=rng)
        if is_vowel:
            signal = (1.0 - 0.35 * noise_amt) * voiced + 0.20 * noise_burst
        else:
            signal = (1.0 - noise_amt) * 0.35 * voiced + noise_burst

        env = _phoneme_envelope(num_samples, sample_rate, duration_sec=duration_sec, is_vowel=is_vowel)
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
    sample_rate: int = 16000,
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
