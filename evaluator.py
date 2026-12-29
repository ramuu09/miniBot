"""Evaluation routines for tiny weight-space minibots."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from model import (
    WeightDict,
    feature_controller,
    feature_even_odd,
    feature_gt_half,
    feature_needs_attention,
    feature_plant_water,
    feature_xor,
    feature_xor_raw,
    forward,
    forward_sigmoid,
)


@dataclass(frozen=True)
class EvalResult:
    """Evaluation metrics for a candidate weight set."""

    loss: float
    score: float


def mse_loss(predictions: np.ndarray, targets: np.ndarray) -> float:
    """Compute mean squared error between predictions and targets."""
    return float(np.mean((predictions - targets) ** 2))


def evaluate(
    weights: WeightDict,
    inputs: np.ndarray,
    targets: np.ndarray,
) -> EvalResult:
    """Score a minibot weight set using negative MSE (higher is better)."""
    predictions = forward(weights, inputs)
    loss = mse_loss(predictions, targets)
    return EvalResult(loss=loss, score=-loss)


def make_default_task(
    input_dim: int = 8,
    output_dim: int = 2,
    num_samples: int = 128,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a lightweight synthetic regression task for testing."""
    gen = rng if rng is not None else np.random.default_rng()
    inputs = gen.uniform(-1.0, 1.0, size=(num_samples, input_dim))
    proj = gen.normal(0.0, 1.0, size=(input_dim, output_dim))
    targets = np.sin(inputs @ proj) + 0.25 * np.cos(inputs[:, :output_dim])
    return inputs, targets


def evaluate_even_odd(weights: WeightDict) -> float:
    """Evaluate even/odd accuracy on numbers 0..19 (0=even, 1=odd) using 2D features and sigmoid output."""
    numbers = np.arange(20, dtype=np.float64)
    inputs = feature_even_odd(numbers)
    targets = (np.arange(20) % 2).astype(int)
    probabilities = forward_sigmoid(weights, inputs).ravel()
    predictions = (probabilities >= 0.5).astype(int)
    return float(np.mean(predictions == targets))


def evaluate_even_odd_soft(weights: WeightDict) -> EvalResult:
    """Evaluate even/odd using negative MSE on 2D-feature sigmoid outputs (higher is better)."""
    numbers = np.arange(20, dtype=np.float64)
    inputs = feature_even_odd(numbers)
    targets = (np.arange(20) % 2).astype(np.float64)
    probabilities = forward_sigmoid(weights, inputs).ravel()
    loss = mse_loss(probabilities, targets)
    return EvalResult(loss=loss, score=-loss)


def _gt_half_data() -> tuple[np.ndarray, np.ndarray]:
    """Balanced 20-point grid on [0, 1] for the 'x > 0.5' classification task."""
    values = np.linspace(0.0, 1.0, 20, dtype=np.float64)
    inputs = values.reshape(-1, 1)
    targets = (values > 0.5).astype(np.float64)
    return inputs, targets


def evaluate_gt_half(weights: WeightDict) -> float:
    """Evaluate hard accuracy for the 'x > 0.5' task using sigmoid output."""
    inputs, targets = _gt_half_data()
    probabilities = forward_sigmoid(weights, inputs).ravel()
    predictions = (probabilities >= 0.5).astype(int)
    return float(np.mean(predictions == targets.astype(int)))


def evaluate_gt_half_soft(weights: WeightDict) -> EvalResult:
    """Evaluate 'x > 0.5' using negative MSE on sigmoid outputs (higher is better)."""
    inputs, targets = _gt_half_data()
    probabilities = forward_sigmoid(weights, inputs).ravel()
    loss = mse_loss(probabilities, targets)
    return EvalResult(loss=loss, score=-loss)


def evaluate_gt_half_same(weights: WeightDict) -> float:
    """Evaluate hard accuracy for the 2->4->1 'x > 0.5' bot using [x, 0.0] features."""
    raw_inputs, targets = _gt_half_data()
    inputs = feature_gt_half(raw_inputs.ravel())
    probabilities = forward_sigmoid(weights, inputs).ravel()
    predictions = (probabilities >= 0.5).astype(int)
    return float(np.mean(predictions == targets.astype(int)))


def evaluate_gt_half_same_soft(weights: WeightDict) -> EvalResult:
    """Evaluate 2->4->1 'x > 0.5' using negative MSE on sigmoid outputs (higher is better)."""
    raw_inputs, targets = _gt_half_data()
    inputs = feature_gt_half(raw_inputs.ravel())
    probabilities = forward_sigmoid(weights, inputs).ravel()
    loss = mse_loss(probabilities, targets)
    return EvalResult(loss=loss, score=-loss)


def _controller_data(threshold: float = 5.0) -> tuple[np.ndarray, np.ndarray]:
    """Balanced 20-point dataset: 10 small (prefer gt_half=0) and 10 large (prefer even_odd=1)."""
    xs = np.array(
        [
            -4.0, -2.0, 0.0, 0.2, 0.5, 0.8, 1.0, 2.5, 4.0, 5.0,
            -14.0, -11.0, -8.0, -6.0, 6.0, 7.0, 8.0, 10.0, 12.0, 15.0,
        ],
        dtype=np.float64,
    )
    inputs = feature_controller(xs, threshold=threshold)
    targets = (np.abs(xs) > threshold).astype(np.float64)
    return inputs, targets


def evaluate_controller(weights: WeightDict, threshold: float = 5.0) -> float:
    """Evaluate hard routing accuracy for the 2->2->1 controller minibot."""
    inputs, targets = _controller_data(threshold=threshold)
    probabilities = forward_sigmoid(weights, inputs).ravel()
    predictions = (probabilities >= 0.5).astype(int)
    return float(np.mean(predictions == targets.astype(int)))


def evaluate_controller_soft(weights: WeightDict, threshold: float = 5.0) -> EvalResult:
    """Evaluate the 2->2->1 controller using negative MSE on sigmoid outputs."""
    inputs, targets = _controller_data(threshold=threshold)
    probabilities = forward_sigmoid(weights, inputs).ravel()
    loss = mse_loss(probabilities, targets)
    return EvalResult(loss=loss, score=-loss)


def _xor_data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Classic 2-input XOR truth table with [x1, x2, x1*x2] features."""
    pairs = np.array(
        [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]],
        dtype=np.float64,
    )
    inputs = feature_xor(pairs)
    targets = np.array([0.0, 1.0, 1.0, 0.0], dtype=np.float64)
    return pairs, inputs, targets


def evaluate_xor(weights: WeightDict) -> float:
    """Evaluate hard accuracy on the 4 XOR truth-table cases using sigmoid output."""
    _, inputs, targets = _xor_data()
    probabilities = forward_sigmoid(weights, inputs).ravel()
    predictions = (probabilities >= 0.5).astype(int)
    return float(np.mean(predictions == targets.astype(int)))


def evaluate_xor_soft(weights: WeightDict) -> EvalResult:
    """Evaluate 2-input XOR using negative MSE on sigmoid outputs (higher is better)."""
    _, inputs, targets = _xor_data()
    probabilities = forward_sigmoid(weights, inputs).ravel()
    loss = mse_loss(probabilities, targets)
    return EvalResult(loss=loss, score=-loss)


def _xor_raw_data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Classic 2-input XOR truth table with raw [x1, x2] features (no interaction term)."""
    pairs = np.array(
        [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]],
        dtype=np.float64,
    )
    inputs = feature_xor_raw(pairs)
    targets = np.array([0.0, 1.0, 1.0, 0.0], dtype=np.float64)
    return pairs, inputs, targets


def evaluate_xor_raw(weights: WeightDict) -> float:
    """Evaluate hard accuracy on the 4 raw XOR cases using sigmoid output."""
    _, inputs, targets = _xor_raw_data()
    probabilities = forward_sigmoid(weights, inputs).ravel()
    predictions = (probabilities >= 0.5).astype(int)
    return float(np.mean(predictions == targets.astype(int)))


def evaluate_xor_raw_soft(weights: WeightDict) -> EvalResult:
    """Evaluate raw 2-input XOR using negative MSE on sigmoid outputs (higher is better)."""
    _, inputs, targets = _xor_raw_data()
    probabilities = forward_sigmoid(weights, inputs).ravel()
    loss = mse_loss(probabilities, targets)
    return EvalResult(loss=loss, score=-loss)


def _plant_water_data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """20 balanced realistic readings: [soil_moisture, hours_since_last_water].

    Target is 1 if soil_moisture < 0.35 or hours_since_last_water > 0.7, else 0.
    """
    pairs = np.array(
        [
            # Label 0: moist enough and watered recently (10 points)
            [0.40, 0.10], [0.50, 0.20], [0.60, 0.15], [0.70, 0.30], [0.80, 0.25],
            [0.90, 0.10], [0.45, 0.50], [0.65, 0.60], [0.75, 0.65], [0.55, 0.40],
            # Label 1: dry soil or overdue for watering (10 points)
            [0.10, 0.90], [0.20, 0.85], [0.30, 0.75], [0.15, 0.20], [0.25, 0.40],
            [0.32, 0.55], [0.50, 0.80], [0.70, 0.90], [0.85, 0.85], [0.40, 0.95],
        ],
        dtype=np.float64,
    )
    inputs = feature_plant_water(pairs)
    targets = ((pairs[:, 0] < 0.35) | (pairs[:, 1] > 0.7)).astype(np.float64)
    return pairs, inputs, targets


def evaluate_plant_water(weights: WeightDict) -> float:
    """Evaluate hard accuracy on the 20 plant-watering readings using sigmoid output."""
    _, inputs, targets = _plant_water_data()
    probabilities = forward_sigmoid(weights, inputs).ravel()
    predictions = (probabilities >= 0.5).astype(int)
    return float(np.mean(predictions == targets.astype(int)))


def evaluate_plant_water_soft(weights: WeightDict) -> EvalResult:
    """Evaluate plant watering using negative MSE on sigmoid outputs (higher is better)."""
    _, inputs, targets = _plant_water_data()
    probabilities = forward_sigmoid(weights, inputs).ravel()
    loss = mse_loss(probabilities, targets)
    return EvalResult(loss=loss, score=-loss)


def _needs_attention_data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """30 realistic readings: [activity_drop, time_since_check, value_deviation] in [0, 1].

    Base rule: 1 if (activity_drop > 0.6 and time_since_check > 0.4)
               or (value_deviation > 0.75)
               or (activity_drop > 0.45 and value_deviation > 0.5).
    Adds deterministic label noise on 2 borderline points (indices 14 and 15).
    """
    triples = np.array(
        [
            # Normal / low-risk readings (15 points)
            [0.05, 0.10, 0.12], [0.15, 0.20, 0.18], [0.22, 0.15, 0.25],
            [0.10, 0.45, 0.20], [0.28, 0.35, 0.30], [0.35, 0.25, 0.15],
            [0.40, 0.30, 0.28], [0.18, 0.60, 0.35], [0.30, 0.70, 0.40],
            [0.42, 0.55, 0.42], [0.50, 0.25, 0.35], [0.65, 0.20, 0.30],
            [0.72, 0.30, 0.22], [0.25, 0.80, 0.58], [0.58, 0.38, 0.48],
            # Needs-attention readings (15 points)
            [0.62, 0.45, 0.25], [0.70, 0.55, 0.32], [0.82, 0.60, 0.40],
            [0.90, 0.75, 0.55], [0.68, 0.85, 0.20], [0.15, 0.20, 0.80],
            [0.30, 0.35, 0.88], [0.10, 0.50, 0.92], [0.42, 0.15, 0.79],
            [0.50, 0.30, 0.55], [0.55, 0.25, 0.62], [0.48, 0.60, 0.58],
            [0.58, 0.50, 0.68], [0.75, 0.48, 0.70], [0.85, 0.90, 0.85],
        ],
        dtype=np.float64,
    )
    inputs = feature_needs_attention(triples)
    ad, tc, vd = triples[:, 0], triples[:, 1], triples[:, 2]
    targets = (
        ((ad > 0.6) & (tc > 0.4))
        | (vd > 0.75)
        | ((ad > 0.45) & (vd > 0.5))
    ).astype(np.float64)
    # Deterministic label noise on 2 borderline points.
    targets[14] = 1.0 - targets[14]
    targets[15] = 1.0 - targets[15]
    return triples, inputs, targets


def evaluate_needs_attention(weights: WeightDict) -> float:
    """Evaluate hard accuracy on the 30 needs-attention readings."""
    _, inputs, targets = _needs_attention_data()
    probabilities = forward_sigmoid(weights, inputs).ravel()
    predictions = (probabilities >= 0.5).astype(int)
    return float(np.mean(predictions == targets.astype(int)))


def evaluate_needs_attention_soft(weights: WeightDict) -> EvalResult:
    """Evaluate needs-attention using negative MSE on sigmoid outputs (higher is better)."""
    _, inputs, targets = _needs_attention_data()
    probabilities = forward_sigmoid(weights, inputs).ravel()
    loss = mse_loss(probabilities, targets)
    return EvalResult(loss=loss, score=-loss)

