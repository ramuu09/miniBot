"""Fragment-based TTS library and renderer for the minibot swarm.

Pre-generates 10 short classical waveform fragments (0.08–0.14 s at 16 kHz):
5 formant-shaped vowels ('ah', 'eh', 'ee', 'oh', 'oo') and 5 consonant-like
fragments ('noise_h', 'noise_s', 'noise_t', 'noise_b', 'soft_l').
"""

from __future__ import annotations

import numpy as np

from model import WeightDict
from tts_audio import _biquad_bandpass, _glottal_source
from tts_swarm import compose_tts

DEFAULT_SAMPLE_RATE = 16000


def _make_vowel_fragment(
    f0: float,
    formants: tuple[tuple[float, float, float], ...],
    duration_sec: float,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> np.ndarray:
    """Synthesize a 3-formant vowel fragment from a glottal source."""
    num_samples = max(1, int(round(duration_sec * sample_rate)))
    source = _glottal_source(num_samples, f0=f0, sample_rate=sample_rate, num_harmonics=10)

    signal = np.zeros(num_samples, dtype=np.float64)
    for center_hz, bandwidth_hz, gain in formants:
        res = _biquad_bandpass(source, center_hz=center_hz, bandwidth_hz=bandwidth_hz, sample_rate=sample_rate)
        signal += gain * res

    signal += 0.08 * source
    peak = float(np.max(np.abs(signal)))
    if peak > 1e-8:
        signal /= peak

    # Gentle onset/offset envelope.
    fade = min(num_samples // 4, max(1, int(0.010 * sample_rate)))
    env = np.ones(num_samples, dtype=np.float64)
    env[:fade] = np.linspace(0.0, 1.0, fade)
    env[-fade:] = np.linspace(1.0, 0.0, fade)
    return (0.8 * signal * env).astype(np.float32)


def _make_noise_fragment(
    center_hz: float,
    bandwidth_hz: float,
    duration_sec: float,
    decay_rate: float,
    seed: int,
    voiced_mix: float = 0.0,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> np.ndarray:
    """Synthesize a filtered noise / fricative / plosive consonant fragment."""
    num_samples = max(1, int(round(duration_sec * sample_rate)))
    rng = np.random.default_rng(seed)
    white = rng.normal(0.0, 1.0, size=num_samples)
    band = _biquad_bandpass(white, center_hz=center_hz, bandwidth_hz=bandwidth_hz, sample_rate=sample_rate)
    peak = float(np.max(np.abs(band)))
    if peak > 1e-8:
        band /= peak

    if voiced_mix > 0.0:
        voice = _glottal_source(num_samples, f0=140.0, sample_rate=sample_rate, num_harmonics=6)
        signal = (1.0 - voiced_mix) * band + voiced_mix * voice
    else:
        signal = band

    t_norm = np.linspace(0.0, 1.0, num_samples, dtype=np.float64)
    env = np.minimum(1.0, t_norm / 0.12) * np.exp(-decay_rate * t_norm)
    tail = min(num_samples // 4, max(1, int(0.006 * sample_rate)))
    env[-tail:] *= np.linspace(1.0, 0.0, tail)

    out = signal * env
    out_peak = float(np.max(np.abs(out)))
    if out_peak > 1e-8:
        out /= out_peak
    return (0.7 * out).astype(np.float32)


def _build_fragment_library(sample_rate: int = DEFAULT_SAMPLE_RATE) -> dict[str, np.ndarray]:
    """Pre-generate 10 short voice-like waveform fragments."""
    return {
        # 5 vowel-like fragments (3 strong formant resonances each)
        "ah": _make_vowel_fragment(
            f0=155.0,
            formants=((730.0, 100.0, 1.0), (1090.0, 130.0, 0.8), (2440.0, 180.0, 0.45)),
            duration_sec=0.14,
            sample_rate=sample_rate,
        ),
        "eh": _make_vowel_fragment(
            f0=165.0,
            formants=((530.0, 95.0, 1.0), (1840.0, 140.0, 0.85), (2480.0, 180.0, 0.45)),
            duration_sec=0.13,
            sample_rate=sample_rate,
        ),
        "ee": _make_vowel_fragment(
            f0=175.0,
            formants=((270.0, 80.0, 1.0), (2290.0, 140.0, 0.85), (3010.0, 200.0, 0.40)),
            duration_sec=0.13,
            sample_rate=sample_rate,
        ),
        "oh": _make_vowel_fragment(
            f0=150.0,
            formants=((570.0, 95.0, 1.0), (840.0, 110.0, 0.85), (2410.0, 180.0, 0.35)),
            duration_sec=0.14,
            sample_rate=sample_rate,
        ),
        "oo": _make_vowel_fragment(
            f0=145.0,
            formants=((300.0, 80.0, 1.0), (870.0, 110.0, 0.80), (2240.0, 180.0, 0.30)),
            duration_sec=0.13,
            sample_rate=sample_rate,
        ),
        # 5 consonant-like fragments (fricative, plosive, breathy, voiced burst, liquid)
        "noise_h": _make_noise_fragment(1400.0, 1200.0, 0.09, decay_rate=2.2, seed=1, sample_rate=sample_rate),
        "noise_s": _make_noise_fragment(4800.0, 1800.0, 0.11, decay_rate=1.8, seed=2, sample_rate=sample_rate),
        "noise_t": _make_noise_fragment(3200.0, 1500.0, 0.08, decay_rate=4.2, seed=3, sample_rate=sample_rate),
        "noise_b": _make_noise_fragment(900.0, 700.0, 0.09, decay_rate=3.0, seed=4, voiced_mix=0.45, sample_rate=sample_rate),
        "soft_l": _make_vowel_fragment(
            f0=145.0,
            formants=((380.0, 120.0, 0.85), (1050.0, 180.0, 0.55), (2500.0, 220.0, 0.25)),
            duration_sec=0.10,
            sample_rate=sample_rate,
        ),
    }


FRAGMENT_LIBRARY: dict[str, np.ndarray] = _build_fragment_library(DEFAULT_SAMPLE_RATE)


def get_fragment(label: str) -> np.ndarray:
    """Return a copy of the waveform fragment for the given label."""
    if label not in FRAGMENT_LIBRARY:
        raise KeyError(
            f"Unknown fragment label '{label}'. Available: {sorted(FRAGMENT_LIBRARY)}"
        )
    return FRAGMENT_LIBRARY[label].copy()


def char_to_fragment_label(char: str, char_type: str) -> str:
    """Map character + char_type bot decision to a fragment library label."""
    ch = char.lower()
    if char_type == "vowel":
        if ch == "a":
            return "ah"
        if ch == "e":
            return "eh"
        if ch == "i":
            return "ee"
        if ch == "o":
            return "oh"
        if ch == "u":
            return "oo"
        return "ah"

    if ch in ("s", "z", "f", "v", "x"):
        return "noise_s"
    if ch in ("t", "k", "p", "c", "q"):
        return "noise_t"
    if ch in ("h", "w", "y"):
        return "noise_h"
    if ch in ("l", "r", "m", "n"):
        return "soft_l"
    return "noise_b"


def _resample_to_length(segment: np.ndarray, target_length: int) -> np.ndarray:
    """Resample a 1-D array linearly to target_length samples."""
    target_length = max(1, int(target_length))
    if segment.size <= 1:
        return np.zeros(target_length, dtype=np.float32)
    old_idx = np.linspace(0.0, 1.0, segment.size, dtype=np.float64)
    new_idx = np.linspace(0.0, 1.0, target_length, dtype=np.float64)
    return np.interp(new_idx, old_idx, segment).astype(np.float32)


def _crossfade_concat(segments: list[np.ndarray], crossfade_samples: int) -> np.ndarray:
    """Concatenate 1-D audio segments with tiny linear cross-fades."""
    if not segments:
        return np.zeros(0, dtype=np.float32)

    output = segments[0].astype(np.float64).copy()
    for seg in segments[1:]:
        nxt = seg.astype(np.float64)
        cf = min(crossfade_samples, output.size // 2, nxt.size // 2)
        if cf > 0:
            fade_out = np.linspace(1.0, 0.0, cf, dtype=np.float64)
            fade_in = np.linspace(0.0, 1.0, cf, dtype=np.float64)
            overlap = output[-cf:] * fade_out + nxt[:cf] * fade_in
            output = np.concatenate([output[:-cf], overlap, nxt[cf:]])
        else:
            output = np.concatenate([output, nxt])

    peak = float(np.max(np.abs(output)))
    if peak > 0.99:
        output = output * (0.95 / peak)
    return output.astype(np.float32)


def render_with_fragments(
    text: str,
    char_bot: WeightDict,
    dur_bot: WeightDict,
    pitch_bot: WeightDict,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    crossfade_ms: float = 10.0,
    min_duration: float = 0.06,
    max_duration: float = 0.26,
) -> np.ndarray:
    """Render text by selecting fragments and applying pitch-shift, duration scaling, and cross-fades."""
    sequence = compose_tts(text, char_bot, dur_bot, pitch_bot)
    segments: list[np.ndarray] = []

    for item in sequence:
        label = char_to_fragment_label(str(item["char"]), str(item["char_type"]))
        frag = get_fragment(label)

        dur_norm = float(np.clip(float(item["duration"]), 0.0, 1.0))
        pitch_norm = float(np.clip(float(item["pitch"]), 0.0, 1.0))

        # Simple pitch shift via resampling factor in [0.80, 1.30] around neutral 0.5.
        pitch_ratio = 0.80 + pitch_norm * 0.50
        shifted_len = max(1, int(round(frag.size / pitch_ratio)))
        pitched = _resample_to_length(frag, shifted_len)

        # Stretch or truncate according to duration bot.
        target_dur = min_duration + dur_norm * (max_duration - min_duration)
        target_samples = max(1, int(round(target_dur * sample_rate)))
        if pitched.size >= target_samples:
            shaped = pitched[:target_samples].copy()
        else:
            shaped = _resample_to_length(pitched, target_samples)

        segments.append(shaped)

    crossfade_samples = max(0, int(round((crossfade_ms / 1000.0) * sample_rate)))
    return _crossfade_concat(segments, crossfade_samples=crossfade_samples)
