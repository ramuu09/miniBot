"""Forward execution and scoring routines for a weight-space minibot."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from weight_writer import WeightDict


@dataclass(frozen=True)
class EvalResult:
    """Container for evaluation metrics on a task batch."""

    loss: float
    score: float


def forward(weights: WeightDict, inputs: np.ndarray) -> np.ndarray:
    """Run a two-layer MLP forward pass (tanh hidden layer, linear output)."""
    hidden = np.tanh(inputs @ weights["W1"] + weights["b1"])
    return hidden @ weights["W2"] + weights["b2"]


def mse_loss(predictions: np.ndarray, targets: np.ndarray) -> float:
    """Compute mean squared error between predictions and targets."""
    return float(np.mean((predictions - targets) ** 2))


def evaluate(
    weights: WeightDict,
    inputs: np.ndarray,
    targets: np.ndarray,
) -> EvalResult:
    """Evaluate a minibot weight set; higher score is better (-MSE)."""
    predictions = forward(weights, inputs)
    loss = mse_loss(predictions, targets)
    return EvalResult(loss=loss, score=-loss)


def make_default_task(
    input_dim: int = 4,
    output_dim: int = 2,
    num_samples: int = 128,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a simple nonlinear regression task for local smoke testing."""
    gen = rng if rng is not None else np.random.default_rng()
    inputs = gen.uniform(-1.0, 1.0, size=(num_samples, input_dim))
    proj = gen.normal(0.0, 1.0, size=(input_dim, output_dim))
    targets = np.sin(inputs @ proj) + 0.25 * np.cos(inputs[:, :output_dim])
    return inputs, targets
