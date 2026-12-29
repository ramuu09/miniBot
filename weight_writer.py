"""Utilities for initializing, mutating, blending, and persisting minibot weights."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np

WeightDict = Dict[str, np.ndarray]


def init_weights(
    input_dim: int,
    hidden_dim: int,
    output_dim: int,
    rng: np.random.Generator | None = None,
) -> WeightDict:
    """Initialize parameters for a minimal two-layer MLP in weight space."""
    gen = rng if rng is not None else np.random.default_rng()
    scale_1 = np.sqrt(2.0 / (input_dim + hidden_dim))
    scale_2 = np.sqrt(2.0 / (hidden_dim + output_dim))
    return {
        "W1": gen.normal(0.0, scale_1, size=(input_dim, hidden_dim)),
        "b1": np.zeros(hidden_dim, dtype=np.float64),
        "W2": gen.normal(0.0, scale_2, size=(hidden_dim, output_dim)),
        "b2": np.zeros(output_dim, dtype=np.float64),
    }


def clone_weights(weights: WeightDict) -> WeightDict:
    """Return a deep copy of a weight dictionary."""
    return {name: array.copy() for name, array in weights.items()}


def perturb_weights(
    weights: WeightDict,
    noise_scale: float,
    rng: np.random.Generator | None = None,
) -> WeightDict:
    """Create a mutated candidate by adding Gaussian noise in weight space."""
    gen = rng if rng is not None else np.random.default_rng()
    return {
        name: array + gen.normal(0.0, noise_scale, size=array.shape)
        for name, array in weights.items()
    }


def blend_weights(base: WeightDict, candidate: WeightDict, alpha: float) -> WeightDict:
    """Linearly interpolate between two weight dictionaries."""
    if base.keys() != candidate.keys():
        raise ValueError("Weight dictionaries must have matching keys.")
    return {
        name: (1.0 - alpha) * base[name] + alpha * candidate[name]
        for name in base
    }


def save_weights(weights: WeightDict, path: str | Path) -> Path:
    """Save weights to a compressed NumPy archive (.npz)."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_path, **weights)
    return output_path


def load_weights(path: str | Path) -> WeightDict:
    """Load weights from a NumPy archive (.npz)."""
    with np.load(path) as data:
        return {name: data[name].copy() for name in data.files}
