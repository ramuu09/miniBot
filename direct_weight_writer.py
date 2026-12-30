"""Direct agent-written weights and looped validation for the 2->4->1 duration bot."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from evaluator import mse_loss
from model import WeightDict, forward_sigmoid
from tts_swarm import _build_training_data
from weight_writer import save_minibot


def propose_duration_weights(attempt: int = 0) -> WeightDict:
    """Return explicit, hand-crafted WeightDict for the 2->4->1 duration model.

    Inputs are [is_vowel, pos] where is_vowel in {0, 1} and pos in [0, 1].
    Targets are:
      - non-final consonant (0, <1): 0.25 (logit ~ -1.10)
      - final consonant     (0,  1): 0.45 (logit ~ -0.20)
      - non-final vowel     (1, <1): 0.70 (logit ~ +0.85)
      - final vowel         (1,  1): 0.90 (logit ~ +2.20)

    Hidden unit roles:
      - h0: vowel detector (shifts strongly positive when is_vowel = 1)
      - h1: word-final detector (activates sharply only when pos is near 1.0)
      - h2: weak vowel+final interaction term for extra boost on final vowels
      - h3: zeroed out (kept unused so the weight matrix remains interpretable)
    """
    if attempt == 0:
        # Initial conservative hand-crafted weights:
        # h0 separates vowel vs consonant moderately, h1 detects pos near 1.0,
        # and W2/b2 map those activations toward sigmoid outputs ~0.25/0.45/0.70/0.90.
        w1 = np.array(
            [
                [2.5, 0.0, 1.5, 0.0],
                [0.0, 8.0, 4.0, 0.0],
            ],
            dtype=np.float64,
        )
        b1 = np.array([-1.2, -7.0, -4.5, 0.0], dtype=np.float64)
        w2 = np.array(
            [
                [1.15],
                [0.58],
                [0.12],
                [0.0],
            ],
            dtype=np.float64,
        )
        b2 = np.array([0.45], dtype=np.float64)
    elif attempt == 1:
        # Tighter vowel separation and sharper word-final threshold to reduce MAE.
        w1 = np.array(
            [
                [3.0, 0.0, 2.0, 0.0],
                [0.0, 10.0, 6.0, 0.0],
            ],
            dtype=np.float64,
        )
        b1 = np.array([-1.5, -8.5, -6.5, 0.0], dtype=np.float64)
        w2 = np.array(
            [
                [1.10],
                [0.62],
                [0.20],
                [0.0],
            ],
            dtype=np.float64,
        )
        b2 = np.array([0.60], dtype=np.float64)
    elif attempt == 2:
        # Slightly stronger output bias calibration for non-final vowels and final consonants.
        w1 = np.array(
            [
                [3.5, 0.0, 2.5, 0.0],
                [0.0, 12.0, 8.0, 0.0],
            ],
            dtype=np.float64,
        )
        b1 = np.array([-1.75, -10.5, -9.0, 0.0], dtype=np.float64)
        w2 = np.array(
            [
                [1.06],
                [0.60],
                [0.18],
                [0.0],
            ],
            dtype=np.float64,
        )
        b2 = np.array([0.68], dtype=np.float64)
    elif attempt == 3:
        # Fine-tuned logit offsets using exact target logits (-1.10, -0.20, +0.85, +2.20).
        w1 = np.array(
            [
                [4.0, 0.0, 3.0, 0.0],
                [0.0, 14.0, 10.0, 0.0],
            ],
            dtype=np.float64,
        )
        b1 = np.array([-2.0, -12.0, -11.5, 0.0], dtype=np.float64)
        w2 = np.array(
            [
                [1.02],
                [0.57],
                [0.23],
                [0.0],
            ],
            dtype=np.float64,
        )
        b2 = np.array([0.74], dtype=np.float64)
    else:
        # Final crisp step-like detectors with interaction boost for final vowels.
        w1 = np.array(
            [
                [5.0, 0.0, 4.0, 0.0],
                [0.0, 16.0, 12.0, 0.0],
            ],
            dtype=np.float64,
        )
        b1 = np.array([-2.5, -14.0, -14.0, 0.0], dtype=np.float64)
        w2 = np.array(
            [
                [0.98],
                [0.55],
                [0.25],
                [0.0],
            ],
            dtype=np.float64,
        )
        b2 = np.array([0.72], dtype=np.float64)

    return {"W1": w1, "b1": b1, "W2": w2, "b2": b2}


def _evaluate_duration(weights: WeightDict, inputs: np.ndarray, targets: np.ndarray) -> tuple[float, float]:
    """Return (accuracy_like_score=1-MAE, mse_loss) on the duration dataset."""
    preds = forward_sigmoid(weights, inputs).ravel()
    accuracy = float(max(0.0, 1.0 - np.mean(np.abs(preds - targets))))
    loss = mse_loss(preds, targets)
    return accuracy, loss


def run_direct_duration_validation(
    max_attempts: int = 5,
    target_accuracy: float = 0.90,
    weights_path: str | Path = "minibots/duration_direct.npy",
) -> tuple[WeightDict, float, list[dict[str, float]]]:
    """Validate direct-written duration weights for up to max_attempts and save the best."""
    _, (dur_x, dur_y), _ = _build_training_data()

    best_weights: WeightDict | None = None
    best_accuracy = -1.0
    history: list[dict[str, float]] = []

    for attempt in range(max_attempts):
        weights = propose_duration_weights(attempt=attempt)
        accuracy, loss = _evaluate_duration(weights, dur_x, dur_y)
        history.append(
            {
                "attempt": attempt + 1,
                "accuracy": accuracy,
                "mse_loss": loss,
            }
        )
        print(
            f"  Attempt {attempt + 1}/{max_attempts} | "
            f"accuracy={accuracy:.4f} | mse={loss:.6f}"
        )

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_weights = {name: arr.copy() for name, arr in weights.items()}

        if accuracy >= target_accuracy:
            break

    assert best_weights is not None
    out_weights, out_meta = save_minibot(
        best_weights,
        weights_path=weights_path,
        task_name="duration_direct",
        accuracy=best_accuracy,
    )

    # Annotate metadata JSON to clearly record that these weights are direct-written.
    metadata = json.loads(out_meta.read_text(encoding="utf-8"))
    metadata["method"] = "direct-written"
    metadata["attempts"] = len(history)
    metadata["target_accuracy"] = float(target_accuracy)
    metadata["architecture"] = "2->4->1"
    out_meta.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    return best_weights, best_accuracy, history


def compare_duration_bots(
    direct_path: str | Path = "minibots/duration_direct.npy",
    trained_path: str | Path = "minibots/duration.npy",
    report_path: str | Path = "minibots/duration_direct_validation.json",
    tolerance: float = 0.10,
    char_bot: WeightDict | None = None,
    pitch_bot: WeightDict | None = None,
) -> dict[str, object]:
    """Load both duration bots, compare on all 25 examples and 'hello', and save JSON report."""
    from datetime import datetime, timezone

    from model import count_parameters
    from tts_fragments import DEFAULT_SAMPLE_RATE, render_with_fragments
    from tts_swarm import compose_tts
    from weight_writer import load_minibot_weights

    direct_weights = load_minibot_weights(direct_path)
    trained_weights = load_minibot_weights(trained_path)

    _, (dur_x, dur_y), _ = _build_training_data()

    direct_preds = forward_sigmoid(direct_weights, dur_x).ravel()
    trained_preds = forward_sigmoid(trained_weights, dur_x).ravel()

    direct_acc, direct_mse = _evaluate_duration(direct_weights, dur_x, dur_y)
    trained_acc, trained_mse = _evaluate_duration(trained_weights, dur_x, dur_y)

    direct_hard_acc = float(np.mean(np.abs(direct_preds - dur_y) <= tolerance))
    trained_hard_acc = float(np.mean(np.abs(trained_preds - dur_y) <= tolerance))

    direct_params = count_parameters(direct_weights)
    trained_params = count_parameters(trained_weights)

    print("\nSide-by-side duration validation (all 25 points):")
    print(
        f"  {'#':>2} | {'vow':>3} | {'pos':>5} | {'target':>6} | "
        f"{'direct':>7} | {'trained':>7} | {'diff':>7}"
    )
    print("  " + "-" * 54)
    for i in range(len(dur_y)):
        is_vowel = int(dur_x[i, 0])
        pos = dur_x[i, 1]
        t = dur_y[i]
        dp = direct_preds[i]
        tp = trained_preds[i]
        print(
            f"  {i + 1:>2} | {is_vowel:>3} | {pos:>5.2f} | {t:>6.2f} | "
            f"{dp:>7.4f} | {tp:>7.4f} | {dp - tp:>+7.4f}"
        )

    print("\nDuration validation metrics:")
    print(
        f"  Direct-written | params={direct_params} | 1-MAE={direct_acc:.4f} | "
        f"hard_acc(|err|<={tolerance:.2f})={direct_hard_acc:.4f} | mse={direct_mse:.6f}"
    )
    print(
        f"  Trained bot    | params={trained_params} | 1-MAE={trained_acc:.4f} | "
        f"hard_acc(|err|<={tolerance:.2f})={trained_hard_acc:.4f} | mse={trained_mse:.6f}"
    )

    if direct_acc > trained_acc:
        winner = "direct-written"
    elif trained_acc > direct_acc:
        winner = "trained"
    else:
        winner = "tie"

    print("\nDuration comparison summary:")
    print(f"  Direct-written accuracy : {direct_acc:.4f} (params={direct_params})")
    print(f"  Trained-bot accuracy    : {trained_acc:.4f} (params={trained_params})")
    print(f"  Better model            : {winner}")

    hello_comparison: list[dict[str, object]] = []
    if char_bot is not None and pitch_bot is not None:
        direct_seq = compose_tts("hello", char_bot, direct_weights, pitch_bot)
        trained_seq = compose_tts("hello", char_bot, trained_weights, pitch_bot)
        direct_audio = render_with_fragments("hello", char_bot, direct_weights, pitch_bot)
        trained_audio = render_with_fragments("hello", char_bot, trained_weights, pitch_bot)

        print("\nFragment renderer comparison on 'hello':")
        for d_item, t_item in zip(direct_seq, trained_seq):
            d_dur = float(d_item["duration"])
            t_dur = float(t_item["duration"])
            print(
                f"  '{d_item['char']}' ({d_item['char_type']:<9}) | "
                f"direct_dur={d_dur:.3f} | trained_dur={t_dur:.3f} | diff={d_dur - t_dur:+.3f}"
            )
            hello_comparison.append(
                {
                    "char": d_item["char"],
                    "char_type": d_item["char_type"],
                    "direct_duration": d_dur,
                    "trained_duration": t_dur,
                }
            )
        print(
            f"  Audio length: direct={len(direct_audio) / DEFAULT_SAMPLE_RATE:.3f}s "
            f"vs trained={len(trained_audio) / DEFAULT_SAMPLE_RATE:.3f}s"
        )

    report: dict[str, object] = {
        "method": "direct-written",
        "direct_weights_path": str(direct_path),
        "trained_weights_path": str(trained_path),
        "num_examples": int(len(dur_y)),
        "direct_written_accuracy": float(direct_acc),
        "trained_bot_accuracy": float(trained_acc),
        "direct_written_hard_accuracy": float(direct_hard_acc),
        "trained_bot_hard_accuracy": float(trained_hard_acc),
        "hard_tolerance": float(tolerance),
        "direct_written_mse": float(direct_mse),
        "trained_bot_mse": float(trained_mse),
        "direct_written_params": int(direct_params),
        "trained_bot_params": int(trained_params),
        "better_model": winner,
        "date": datetime.now(timezone.utc).isoformat(),
    }
    if hello_comparison:
        report["hello_durations"] = hello_comparison

    out_report = Path(report_path)
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved validation report to {out_report}")
    return report
