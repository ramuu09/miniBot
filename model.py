"""Tiny MLP model definition for weight-space minibots (< 5,000 parameters)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

MAX_PARAMETERS = 5000
WeightDict = Dict[str, np.ndarray]


@dataclass(frozen=True)
class ModelConfig:
    """Architecture dimensions for a tiny two-layer MLP minibot."""

    input_dim: int = 8
    hidden_dim: int = 32
    output_dim: int = 2

    def num_parameters(self) -> int:
        return (
            self.input_dim * self.hidden_dim
            + self.hidden_dim
            + self.hidden_dim * self.output_dim
            + self.output_dim
        )

    def validate(self, max_parameters: int = MAX_PARAMETERS) -> None:
        total = self.num_parameters()
        if total >= max_parameters:
            raise ValueError(
                f"Model has {total} parameters; must be strictly under {max_parameters}."
            )


def count_parameters(weights: WeightDict) -> int:
    """Return total number of scalar parameters across all weight arrays."""
    return int(sum(arr.size for arr in weights.values()))


def forward(weights: WeightDict, inputs: np.ndarray) -> np.ndarray:
    """Run a forward pass through the two-layer tanh MLP."""
    hidden = np.tanh(inputs @ weights["W1"] + weights["b1"])
    return hidden @ weights["W2"] + weights["b2"]


def forward_sigmoid(weights: WeightDict, inputs: np.ndarray) -> np.ndarray:
    """Run a forward pass and apply a numerically stable sigmoid to the output."""
    logits = np.clip(forward(weights, inputs), -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-logits))


def feature_even_odd(x: float | np.ndarray) -> np.ndarray:
    """Map scalar or 1D array inputs to 2D periodic features: [x % 2, sin(pi * x)]."""
    values = np.asarray(x, dtype=np.float64).ravel()
    return np.column_stack([values % 2.0, np.sin(np.pi * values)])


def feature_gt_half(x: float | np.ndarray) -> np.ndarray:
    """Map scalar or 1D array inputs to 2D features [x, 0.0] for the 2->4->1 gt_half bot."""
    values = np.asarray(x, dtype=np.float64).ravel()
    return np.column_stack([values, np.zeros_like(values)])


def feature_controller(
    x: float | np.ndarray,
    threshold: float = 5.0,
) -> np.ndarray:
    """Map scalar or 1D array inputs to 2D controller features: [abs(x) > threshold, x]."""
    values = np.asarray(x, dtype=np.float64).ravel()
    is_large = (np.abs(values) > threshold).astype(np.float64)
    return np.column_stack([is_large, values])


def feature_xor(pairs: np.ndarray) -> np.ndarray:
    """Map 2-column XOR input pairs (x1, x2) to 3D features: [x1, x2, x1 * x2]."""
    arr = np.asarray(pairs, dtype=np.float64).reshape(-1, 2)
    x1 = arr[:, 0]
    x2 = arr[:, 1]
    return np.column_stack([x1, x2, x1 * x2])


def feature_xor_raw(pairs: np.ndarray) -> np.ndarray:
    """Map 2-column XOR input pairs (x1, x2) to raw 2D features: [x1, x2]."""
    return np.asarray(pairs, dtype=np.float64).reshape(-1, 2)


def feature_plant_water(pairs: np.ndarray) -> np.ndarray:
    """Map [soil_moisture, hours_since_last_water] pairs to raw 2D features."""
    return np.asarray(pairs, dtype=np.float64).reshape(-1, 2)


def feature_needs_attention(triples: np.ndarray) -> np.ndarray:
    """Map [activity_drop, time_since_check, value_deviation] triples to raw 3D features."""
    return np.asarray(triples, dtype=np.float64).reshape(-1, 3)
