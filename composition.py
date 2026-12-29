"""Simple input-routing composition layer for two specialized minibots."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from model import WeightDict, forward_sigmoid

ROUTE_THRESHOLD = 10.0


def select_bot(x: float, threshold: float = ROUTE_THRESHOLD) -> str:
    """Return the name of the specialist bot selected for input x."""
    return "even_odd" if abs(x) > threshold else "gt_half"


def route_by_input(
    weights_even_odd: WeightDict,
    weights_gt_half: WeightDict,
    x: float,
    threshold: float = ROUTE_THRESHOLD,
) -> float:
    """Route input x to either the even/odd or gt_half minibot and return its sigmoid output."""
    inp = np.array([[float(x)]], dtype=np.float64)
    if select_bot(x, threshold=threshold) == "even_odd":
        return float(forward_sigmoid(weights_even_odd, inp).ravel()[0])
    return float(forward_sigmoid(weights_gt_half, inp).ravel()[0])


def make_composed_test_cases() -> tuple[np.ndarray, np.ndarray]:
    """Build 20 mixed test points (10 for gt_half, 10 for even_odd)."""
    gt_half_xs = np.linspace(0.0, 1.0, 10, dtype=np.float64)
    even_odd_xs = np.arange(11, 21, dtype=np.float64)
    xs = np.concatenate([gt_half_xs, even_odd_xs])
    targets = np.array(
        [
            int(round(x)) % 2 if abs(x) > ROUTE_THRESHOLD else int(x > 0.5)
            for x in xs
        ],
        dtype=int,
    )
    return xs, targets


def evaluate_composed(
    weights_even_odd: WeightDict,
    weights_gt_half: WeightDict,
) -> float:
    """Run 20 mixed test points through route_by_input and return hard accuracy."""
    xs, targets = make_composed_test_cases()
    predictions = np.array(
        [
            int(route_by_input(weights_even_odd, weights_gt_half, float(x)) >= 0.5)
            for x in xs
        ],
        dtype=int,
    )
    return float(np.mean(predictions == targets))


def save_composition_metadata(
    path: str | Path = "minibots/composed.json",
    accuracy: float | None = None,
) -> Path:
    """Save a small JSON file describing the two-bot composition and routing rule."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    metadata: dict[str, object] = {
        "bots": {
            "even_odd": "minibots/even_odd.npy",
            "gt_half": "minibots/second_task.npy",
        },
        "routing_rule": f"if abs(x) > {ROUTE_THRESHOLD:g} use even_odd else use gt_half",
        "threshold": ROUTE_THRESHOLD,
        "date": datetime.now(timezone.utc).isoformat(),
    }
    if accuracy is not None:
        metadata["composed_accuracy"] = float(accuracy)
    out_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return out_path
