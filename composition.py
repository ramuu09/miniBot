"""Simple input-routing composition layer for two specialized minibots."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from model import (
    WeightDict,
    feature_controller,
    feature_even_odd,
    feature_gt_half,
    forward_sigmoid,
)

ROUTE_THRESHOLD = 5.0


def select_bot(x: float, threshold: float = ROUTE_THRESHOLD) -> str:
    """Return the name of the specialist bot selected for input x."""
    return "even_odd" if abs(x) > threshold else "gt_half"


def route_with_info(
    weights_even_odd: WeightDict,
    weights_gt_half: WeightDict,
    x: float,
    threshold: float = ROUTE_THRESHOLD,
) -> tuple[str, float]:
    """Return both the chosen bot name and its raw sigmoid output for input x."""
    bot_name = select_bot(x, threshold=threshold)
    if bot_name == "even_odd":
        inp = feature_even_odd(float(x))
        output = float(forward_sigmoid(weights_even_odd, inp).ravel()[0])
    else:
        if weights_gt_half["W1"].shape[0] == 2:
            inp = feature_gt_half(float(x))
        else:
            inp = np.array([[float(x)]], dtype=np.float64)
        output = float(forward_sigmoid(weights_gt_half, inp).ravel()[0])
    return bot_name, output


def route_by_input(
    weights_even_odd: WeightDict,
    weights_gt_half: WeightDict,
    x: float,
    threshold: float = ROUTE_THRESHOLD,
) -> float:
    """Route input x to either the even/odd or gt_half minibot and return its sigmoid output."""
    _, output = route_with_info(weights_even_odd, weights_gt_half, x, threshold=threshold)
    return output


def ensemble_outputs(
    weights_a: WeightDict,
    weights_b: WeightDict,
    x: float,
    alpha: float = 0.5,
) -> float:
    """Run both bots (even_odd and gt_half) with their proper features and blend outputs."""
    inp_a = feature_even_odd(float(x))
    out_a = float(forward_sigmoid(weights_a, inp_a).ravel()[0])

    if weights_b["W1"].shape[0] == 2:
        inp_b = feature_gt_half(float(x))
    else:
        inp_b = np.array([[float(x)]], dtype=np.float64)
    out_b = float(forward_sigmoid(weights_b, inp_b).ravel()[0])

    return float(alpha * out_a + (1.0 - alpha) * out_b)


def make_composed_test_cases(
    threshold: float = ROUTE_THRESHOLD,
) -> tuple[np.ndarray, np.ndarray]:
    """Build 20 balanced mixed test points (10 small <= threshold, 10 large > threshold)."""
    small_xs = np.linspace(0.0, 1.0, 10, dtype=np.float64)
    start_large = int(np.floor(threshold)) + 1
    large_xs = np.arange(start_large, start_large + 10, dtype=np.float64)
    xs = np.concatenate([small_xs, large_xs])
    targets = np.array(
        [
            int(round(x)) % 2 if abs(x) > threshold else int(x > 0.5)
            for x in xs
        ],
        dtype=int,
    )
    return xs, targets


def evaluate_composed(
    weights_even_odd: WeightDict,
    weights_gt_half: WeightDict,
    threshold: float = ROUTE_THRESHOLD,
) -> float:
    """Run 20 balanced test points through route_with_info, print per-bot accuracy, and return overall accuracy."""
    xs, targets = make_composed_test_cases(threshold=threshold)
    stats = {
        "gt_half": {"correct": 0, "total": 0},
        "even_odd": {"correct": 0, "total": 0},
    }

    total_correct = 0
    for x, target in zip(xs, targets):
        bot_name, output = route_with_info(
            weights_even_odd,
            weights_gt_half,
            float(x),
            threshold=threshold,
        )
        pred = int(output >= 0.5)
        is_correct = int(pred == target)
        stats[bot_name]["correct"] += is_correct
        stats[bot_name]["total"] += 1
        total_correct += is_correct

    for bot_name in ("gt_half", "even_odd"):
        c = stats[bot_name]["correct"]
        t = stats[bot_name]["total"]
        acc = (c / t) if t else 0.0
        print(f"  Contribution [{bot_name:<8}]: {c}/{t} ({acc:.2f})")

    return float(total_correct / len(xs))


def evaluate_ensemble(
    weights_a: WeightDict,
    weights_b: WeightDict,
    alpha: float = 0.5,
    threshold: float = ROUTE_THRESHOLD,
) -> float:
    """Evaluate output-level ensemble accuracy on 20 balanced mixed test points."""
    xs, targets = make_composed_test_cases(threshold=threshold)
    predictions = np.array(
        [int(ensemble_outputs(weights_a, weights_b, float(x), alpha=alpha) >= 0.5) for x in xs],
        dtype=int,
    )
    return float(np.mean(predictions == targets))


def save_composition_metadata(
    path: str | Path = "minibots/composed.json",
    threshold: float = ROUTE_THRESHOLD,
    accuracy: float | None = None,
    even_odd_accuracy: float | None = None,
    gt_half_accuracy: float | None = None,
    hybrid_summary: dict[str, object] | None = None,
) -> Path:
    """Save a small JSON file describing the two-bot composition and routing rule."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    metadata: dict[str, object] = {
        "bots": {
            "even_odd": "minibots/even_odd.npy",
            "gt_half": "minibots/second_task.npy",
        },
        "routing_rule": f"if abs(x) > {threshold:g} use even_odd else use gt_half",
        "threshold": float(threshold),
        "date": datetime.now(timezone.utc).isoformat(),
    }
    if even_odd_accuracy is not None:
        metadata["even_odd_accuracy"] = float(even_odd_accuracy)
    if gt_half_accuracy is not None:
        metadata["gt_half_accuracy"] = float(gt_half_accuracy)
    if accuracy is not None:
        metadata["composed_accuracy"] = float(accuracy)
    if hybrid_summary is not None:
        metadata["hybrid_layer1"] = hybrid_summary
    out_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return out_path


def assemble(
    weights_controller: WeightDict,
    weights_even: WeightDict,
    weights_gt: WeightDict,
    x: float,
    threshold: float = ROUTE_THRESHOLD,
) -> tuple[float, str]:
    """Run controller to dynamically blend even_odd and gt_half outputs.

    Returns (weighted_output, preferred_bot_name).
    """
    ctrl_inp = feature_controller(float(x), threshold=threshold)
    mix_weight = float(forward_sigmoid(weights_controller, ctrl_inp).ravel()[0])

    even_inp = feature_even_odd(float(x))
    out_even = float(forward_sigmoid(weights_even, even_inp).ravel()[0])

    if weights_gt["W1"].shape[0] == 2:
        gt_inp = feature_gt_half(float(x))
    else:
        gt_inp = np.array([[float(x)]], dtype=np.float64)
    out_gt = float(forward_sigmoid(weights_gt, gt_inp).ravel()[0])

    blended = mix_weight * out_even + (1.0 - mix_weight) * out_gt
    preferred = "even_odd" if mix_weight >= 0.5 else "gt_half"
    return float(blended), preferred


def evaluate_assembled(
    weights_controller: WeightDict,
    weights_even: WeightDict,
    weights_gt: WeightDict,
    threshold: float = ROUTE_THRESHOLD,
) -> float:
    """Evaluate the 3-bot assembled system on the 20 balanced mixed test points."""
    xs, targets = make_composed_test_cases(threshold=threshold)
    predictions = np.array(
        [
            int(
                assemble(
                    weights_controller,
                    weights_even,
                    weights_gt,
                    float(x),
                    threshold=threshold,
                )[0]
                >= 0.5
            )
            for x in xs
        ],
        dtype=int,
    )
    return float(np.mean(predictions == targets))


def save_assembly_metadata(
    path: str | Path = "minibots/assembled.json",
    threshold: float = ROUTE_THRESHOLD,
    controller_accuracy: float | None = None,
    assembled_accuracy: float | None = None,
    even_odd_accuracy: float | None = None,
    gt_half_accuracy: float | None = None,
) -> Path:
    """Save a short JSON summary of the three-bot dynamic assembly."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    metadata: dict[str, object] = {
        "bots": {
            "controller": "minibots/controller.npy",
            "even_odd": "minibots/even_odd.npy",
            "gt_half": "minibots/gt_half_same.npy",
        },
        "threshold": float(threshold),
        "combination": "mix_weight * even_odd + (1 - mix_weight) * gt_half",
        "date": datetime.now(timezone.utc).isoformat(),
    }
    if controller_accuracy is not None:
        metadata["controller_accuracy"] = float(controller_accuracy)
    if even_odd_accuracy is not None:
        metadata["even_odd_accuracy"] = float(even_odd_accuracy)
    if gt_half_accuracy is not None:
        metadata["gt_half_accuracy"] = float(gt_half_accuracy)
    if assembled_accuracy is not None:
        metadata["assembled_accuracy"] = float(assembled_accuracy)
    out_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return out_path
