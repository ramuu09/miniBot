"""Tiny TTS-related minibot swarm: char_type, duration, and pitch (all 2->4->1)."""

from __future__ import annotations

import numpy as np

from evaluator import EvalResult, mse_loss
from model import ModelConfig, WeightDict, count_parameters, forward_sigmoid
from self_improve import ImprovementConfig, run_improvement_loop
from weight_generator import xavier_weights
from weight_writer import save_minibot

VOWELS = frozenset("aeiou")
SAMPLE_WORDS = ("hello", "bot", "swarm", "cat", "hi", "run", "tone")


def _first_vowel_index(word: str) -> int:
    for idx, ch in enumerate(word.lower()):
        if ch in VOWELS:
            return idx
    return -1


def _build_training_data(
    words: tuple[str, ...] = SAMPLE_WORDS,
) -> tuple[
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
]:
    """Generate 25 realistic character-level labeled examples from short English words."""
    ct_x, ct_y = [], []
    dur_x, dur_y = [], []
    pit_x, pit_y = [], []

    for word in words:
        stress_idx = _first_vowel_index(word)
        length = len(word)
        for i, ch in enumerate(word.lower()):
            is_vowel = 1.0 if ch in VOWELS else 0.0
            is_consonant = 1.0 if (ch.isalpha() and ch not in VOWELS) else 0.0
            pos = i / max(1, length - 1)
            is_stressed = 1.0 if (is_vowel == 1.0 and i == stress_idx) else 0.0

            # char_type: 1 = vowel, 0 = consonant
            ct_x.append([is_vowel, is_consonant])
            ct_y.append(is_vowel)

            # duration (0..1): vowels longer than consonants; word-final lengthened
            if is_vowel == 1.0:
                dur_target = 0.90 if pos >= 0.99 else 0.70
            else:
                dur_target = 0.45 if pos >= 0.99 else 0.25
            dur_x.append([is_vowel, pos])
            dur_y.append(dur_target)

            # pitch (0..1): stressed vowels highest, word-initial consonants mid-low
            if is_stressed == 1.0:
                pit_target = 0.85
            elif is_vowel == 1.0:
                pit_target = 0.60
            elif pos == 0.0:
                pit_target = 0.40
            else:
                pit_target = 0.25
            pit_x.append([is_vowel, is_stressed])
            pit_y.append(pit_target)

    return (
        (np.array(ct_x, dtype=np.float64), np.array(ct_y, dtype=np.float64)),
        (np.array(dur_x, dtype=np.float64), np.array(dur_y, dtype=np.float64)),
        (np.array(pit_x, dtype=np.float64), np.array(pit_y, dtype=np.float64)),
    )


def _train_single_specialist(
    task_name: str,
    inputs: np.ndarray,
    targets: np.ndarray,
    is_binary: bool,
    steps: int = 150,
    population_size: int = 20,
    noise_scale: float = 0.15,
    seed: int = 90,
) -> tuple[WeightDict, float, float]:
    """Train a 2->4->1 specialist using run_improvement_loop and save to minibots/."""
    config = ModelConfig(input_dim=2, hidden_dim=4, output_dim=1)
    config.validate()

    rng = np.random.default_rng(seed)
    init_weights = xavier_weights(config, rng=rng)

    def eval_soft(weights: WeightDict) -> EvalResult:
        preds = forward_sigmoid(weights, inputs).ravel()
        loss = mse_loss(preds, targets)
        return EvalResult(loss=loss, score=-loss)

    def eval_metric(weights: WeightDict) -> float:
        preds = forward_sigmoid(weights, inputs).ravel()
        if is_binary:
            return float(np.mean((preds >= 0.5).astype(int) == targets.astype(int)))
        return float(max(0.0, 1.0 - np.mean(np.abs(preds - targets))))

    loop_cfg = ImprovementConfig(
        steps=steps,
        population_size=population_size,
        noise_scale=noise_scale,
        min_noise_scale=0.01,
        decay=0.985,
        seed=seed,
    )
    outcome = run_improvement_loop(
        initial_weights=init_weights,
        eval_fn=eval_soft,
        config=loop_cfg,
    )
    best_weights = outcome.best_weights
    final_metric = eval_metric(best_weights)
    save_minibot(
        best_weights,
        weights_path=f"minibots/{task_name}.npy",
        task_name=task_name,
        accuracy=final_metric,
    )
    return best_weights, final_metric, outcome.best_result.score


def train_tts_swarm(
    steps: int = 150,
    population_size: int = 20,
    seed: int = 90,
) -> dict[str, tuple[WeightDict, float, float]]:
    """Train and save char_type, duration, and pitch specialists."""
    (ct_x, ct_y), (dur_x, dur_y), (pit_x, pit_y) = _build_training_data()

    results = {}
    results["char_type"] = _train_single_specialist(
        "char_type", ct_x, ct_y, is_binary=True, steps=steps, population_size=population_size, seed=seed
    )
    results["duration"] = _train_single_specialist(
        "duration", dur_x, dur_y, is_binary=False, steps=steps, population_size=population_size, seed=seed + 1
    )
    results["pitch"] = _train_single_specialist(
        "pitch", pit_x, pit_y, is_binary=False, steps=steps, population_size=population_size, seed=seed + 2
    )
    return results


def _build_voice_data() -> tuple[
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
]:
    """Build small labeled datasets for vowel_formant (F1, F2) and consonant_noise."""
    # vowel_formant inputs: [char_type (1=vowel, 0=consonant), pitch (0..1)]
    # targets: normalized [F1, F2] in [0, 1] (mapped to ~300-850 Hz and ~900-2400 Hz)
    vf_x = np.array(
        [
            [1.0, 0.20], [1.0, 0.35], [1.0, 0.50], [1.0, 0.60],
            [1.0, 0.70], [1.0, 0.80], [1.0, 0.85], [1.0, 0.92],
            [0.0, 0.25], [0.0, 0.32], [0.0, 0.40], [0.0, 0.55],
            [1.0, 0.25], [1.0, 0.45], [1.0, 0.65], [1.0, 0.75],
            [0.0, 0.20], [0.0, 0.30], [0.0, 0.38], [0.0, 0.48],
        ],
        dtype=np.float64,
    )
    vf_y = np.array(
        [
            [0.25, 0.15], [0.35, 0.25], [0.65, 0.35], [0.55, 0.45],
            [0.45, 0.60], [0.30, 0.75], [0.22, 0.85], [0.15, 0.90],
            [0.40, 0.40], [0.40, 0.40], [0.40, 0.40], [0.40, 0.40],
            [0.28, 0.18], [0.58, 0.32], [0.50, 0.52], [0.38, 0.68],
            [0.40, 0.40], [0.40, 0.40], [0.40, 0.40], [0.40, 0.40],
        ],
        dtype=np.float64,
    )

    # consonant_noise inputs: [char_type (1=vowel, 0=consonant), 1 - char_type]
    # targets: noise amount in [0, 1] (high for consonants, low breathiness for vowels)
    cn_x = np.array(
        [
            [1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0],
            [1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0],
            [0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0],
            [0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0],
        ],
        dtype=np.float64,
    )
    cn_y = np.array(
        [
            0.04, 0.05, 0.03, 0.06, 0.04, 0.05, 0.04, 0.05, 0.03, 0.06,
            0.80, 0.85, 0.78, 0.82, 0.88, 0.76, 0.84, 0.79, 0.83, 0.81,
        ],
        dtype=np.float64,
    )
    return (vf_x, vf_y), (cn_x, cn_y)


def _train_formant_specialist(
    inputs: np.ndarray,
    targets: np.ndarray,
    steps: int = 150,
    population_size: int = 20,
    noise_scale: float = 0.15,
    seed: int = 95,
) -> tuple[WeightDict, float, float]:
    """Train a 2->4->2 vowel_formant specialist outputting normalized (F1, F2)."""
    config = ModelConfig(input_dim=2, hidden_dim=4, output_dim=2)
    config.validate()

    rng = np.random.default_rng(seed)
    init_weights = xavier_weights(config, rng=rng)

    def eval_soft(weights: WeightDict) -> EvalResult:
        preds = forward_sigmoid(weights, inputs)
        loss = mse_loss(preds, targets)
        return EvalResult(loss=loss, score=-loss)

    loop_cfg = ImprovementConfig(
        steps=steps,
        population_size=population_size,
        noise_scale=noise_scale,
        min_noise_scale=0.01,
        decay=0.985,
        seed=seed,
    )
    outcome = run_improvement_loop(
        initial_weights=init_weights,
        eval_fn=eval_soft,
        config=loop_cfg,
    )
    best_weights = outcome.best_weights
    preds = forward_sigmoid(best_weights, inputs)
    final_metric = float(max(0.0, 1.0 - np.mean(np.abs(preds - targets))))
    save_minibot(
        best_weights,
        weights_path="minibots/vowel_formant.npy",
        task_name="vowel_formant",
        accuracy=final_metric,
    )
    return best_weights, final_metric, outcome.best_result.score


def train_voice_specialists(
    steps: int = 150,
    population_size: int = 20,
    seed: int = 95,
) -> dict[str, tuple[WeightDict, float, float]]:
    """Train and save vowel_formant (2->4->2) and consonant_noise (2->4->1)."""
    (vf_x, vf_y), (cn_x, cn_y) = _build_voice_data()
    return {
        "vowel_formant": _train_formant_specialist(
            vf_x, vf_y, steps=steps, population_size=population_size, seed=seed
        ),
        "consonant_noise": _train_single_specialist(
            "consonant_noise",
            cn_x,
            cn_y,
            is_binary=False,
            steps=steps,
            population_size=population_size,
            seed=seed + 1,
        ),
    }


def compose_tts(
    text: str,
    char_bot: WeightDict,
    dur_bot: WeightDict,
    pitch_bot: WeightDict,
) -> list[dict[str, object]]:
    """Walk each character of text and run char_type, duration, and pitch specialists."""
    stress_idx = _first_vowel_index(text)
    length = len(text)
    sequence: list[dict[str, object]] = []

    for i, ch in enumerate(text):
        lower = ch.lower()
        is_vowel = 1.0 if lower in VOWELS else 0.0
        is_consonant = 1.0 if (lower.isalpha() and lower not in VOWELS) else 0.0
        pos = i / max(1, length - 1)
        is_stressed = 1.0 if (is_vowel == 1.0 and i == stress_idx) else 0.0

        ct_inp = np.array([[is_vowel, is_consonant]], dtype=np.float64)
        ct_prob = float(forward_sigmoid(char_bot, ct_inp).ravel()[0])
        ct_flag = float(ct_prob >= 0.5)

        dur_inp = np.array([[ct_flag, pos]], dtype=np.float64)
        dur_val = float(forward_sigmoid(dur_bot, dur_inp).ravel()[0])

        pit_inp = np.array([[ct_flag, is_stressed]], dtype=np.float64)
        pit_val = float(forward_sigmoid(pitch_bot, pit_inp).ravel()[0])

        sequence.append(
            {
                "char": ch,
                "duration": round(dur_val, 3),
                "pitch": round(pit_val, 3),
                "char_type": "vowel" if ct_flag == 1.0 else "consonant",
            }
        )
    return sequence


def run_tts_demo(
    words: tuple[str, ...] = ("hello", "bot", "swarm"),
    char_bot: WeightDict | None = None,
    dur_bot: WeightDict | None = None,
    pitch_bot: WeightDict | None = None,
) -> None:
    """Print composed TTS sequences for a few short words."""
    if char_bot is None or dur_bot is None or pitch_bot is None:
        raise ValueError("char_bot, dur_bot, and pitch_bot weights are required.")

    for word in words:
        seq = compose_tts(word, char_bot, dur_bot, pitch_bot)
        print(f"  Word '{word}':")
        for item in seq:
            print(
                f"    {item['char']} | type={item['char_type']:<9} | "
                f"dur={item['duration']:.3f} | pitch={item['pitch']:.3f}"
            )
