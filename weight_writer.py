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
    blended: WeightDict = {}
    for name in base:
        if base[name].shape != candidate[name].shape:
            raise ValueError(
                f"Shape mismatch for '{name}': {base[name].shape} vs {candidate[name].shape}."
            )
        blended[name] = (1.0 - alpha) * base[name] + alpha * candidate[name]
    return blended


def merge_minibots(
    weights_a: WeightDict,
    weights_b: WeightDict,
    alpha: float = 0.5,
) -> WeightDict:
    """Merge two minibot weight dictionaries by linear interpolation."""
    return blend_weights(weights_a, weights_b, alpha)


def average_weights(weights_a: WeightDict, weights_b: WeightDict) -> WeightDict:
    """Return the element-wise average of two weight dictionaries (same keys required)."""
    if weights_a.keys() != weights_b.keys():
        raise ValueError("Weight dictionaries must have matching keys.")
    return {
        name: 0.5 * (weights_a[name] + weights_b[name])
        for name in weights_a
    }


def merge_selected_layers(
    weights_a: WeightDict,
    weights_b: WeightDict,
    layer_keys: tuple[str, ...] | list[str] | set[str],
    alpha: float = 0.5,
) -> WeightDict:
    """Blend only the listed layers from weights_a/weights_b and copy the rest from weights_a.

    If a selected layer has a shape mismatch (for example, W1 of shape (2, 4) vs (1, 4)),
    the overlapping slice is blended and the remaining entries stay from weights_a.
    """
    selected = set(layer_keys)
    merged: WeightDict = {}
    for name, arr_a in weights_a.items():
        if name not in selected or name not in weights_b:
            merged[name] = arr_a.copy()
            continue

        arr_b = weights_b[name]
        if arr_a.shape == arr_b.shape:
            merged[name] = (1.0 - alpha) * arr_a + alpha * arr_b
        elif arr_a.ndim == arr_b.ndim:
            result = arr_a.copy()
            slices = tuple(slice(0, min(sa, sb)) for sa, sb in zip(arr_a.shape, arr_b.shape))
            result[slices] = (1.0 - alpha) * arr_a[slices] + alpha * arr_b[slices]
            merged[name] = result
        else:
            raise ValueError(
                f"Cannot merge layer '{name}' with incompatible ranks: "
                f"{arr_a.shape} vs {arr_b.shape}."
            )
    return merged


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


def save_minibot(
    weights: WeightDict,
    weights_path: str | Path = "minibots/even_odd.npy",
    task_name: str = "even_odd",
    accuracy: float = 0.0,
    metadata_path: str | Path | None = None,
) -> tuple[Path, Path]:
    """Save final minibot weights to a .npy file alongside a JSON metadata file."""
    import json
    from datetime import datetime, timezone

    out_weights = Path(weights_path)
    out_weights.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_weights, weights, allow_pickle=True)

    out_meta = Path(metadata_path) if metadata_path is not None else out_weights.with_suffix(".json")
    out_meta.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "task": task_name,
        "accuracy": float(accuracy),
        "date": datetime.now(timezone.utc).isoformat(),
    }
    out_meta.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return out_weights, out_meta


def load_minibot_weights(weights_path: str | Path = "minibots/even_odd.npy") -> WeightDict:
    """Load a minibot weight dictionary saved as a .npy file."""
    loaded = np.load(weights_path, allow_pickle=True).item()
    return {name: np.array(arr, copy=True) for name, arr in loaded.items()}

