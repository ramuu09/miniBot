"""Evaluation routines for tiny weight-space minibots."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from model import WeightDict, forward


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
