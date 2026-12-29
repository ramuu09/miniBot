"""Functions that generate initial minibot weights as NumPy arrays."""

from __future__ import annotations

import numpy as np

from model import MAX_PARAMETERS, ModelConfig, WeightDict, count_parameters


def xavier_weights(
    config: ModelConfig,
    rng: np.random.Generator | None = None,
) -> WeightDict:
    """Generate Xavier-scaled initial weights for a tiny MLP."""
    config.validate(MAX_PARAMETERS)
    gen = rng if rng is not None else np.random.default_rng()
    s1 = np.sqrt(2.0 / (config.input_dim + config.hidden_dim))
    s2 = np.sqrt(2.0 / (config.hidden_dim + config.output_dim))
    return {
        "W1": gen.normal(0.0, s1, size=(config.input_dim, config.hidden_dim)),
        "b1": np.zeros(config.hidden_dim, dtype=np.float64),
        "W2": gen.normal(0.0, s2, size=(config.hidden_dim, config.output_dim)),
        "b2": np.zeros(config.output_dim, dtype=np.float64),
    }


def normal_weights(
    config: ModelConfig,
    std: float = 0.2,
    rng: np.random.Generator | None = None,
) -> WeightDict:
    """Generate Gaussian initial weights with a fixed standard deviation."""
    config.validate(MAX_PARAMETERS)
    gen = rng if rng is not None else np.random.default_rng()
    return {
        "W1": gen.normal(0.0, std, size=(config.input_dim, config.hidden_dim)),
        "b1": np.zeros(config.hidden_dim, dtype=np.float64),
        "W2": gen.normal(0.0, std, size=(config.hidden_dim, config.output_dim)),
        "b2": np.zeros(config.output_dim, dtype=np.float64),
    }


def zeros_weights(config: ModelConfig) -> WeightDict:
    """Generate zero-initialized weights (useful as a neutral baseline)."""
    config.validate(MAX_PARAMETERS)
    return {
        "W1": np.zeros((config.input_dim, config.hidden_dim), dtype=np.float64),
        "b1": np.zeros(config.hidden_dim, dtype=np.float64),
        "W2": np.zeros((config.hidden_dim, config.output_dim), dtype=np.float64),
        "b2": np.zeros(config.output_dim, dtype=np.float64),
    }


def perturb_weights(
    weights: WeightDict,
    noise_scale: float,
    rng: np.random.Generator | None = None,
) -> WeightDict:
    """Return a mutated copy of weights with additive Gaussian noise."""
    total = count_parameters(weights)
    if total >= MAX_PARAMETERS:
        raise ValueError(
            f"Weights have {total} parameters; must be strictly under {MAX_PARAMETERS}."
        )
    gen = rng if rng is not None else np.random.default_rng()
    return {
        name: arr + gen.normal(0.0, noise_scale, size=arr.shape)
        for name, arr in weights.items()
    }


def even_odd_config() -> ModelConfig:
    """Return the tiny 2 -> 4 -> 1 MLP config (17 params) for even/odd classification."""
    return ModelConfig(input_dim=2, hidden_dim=4, output_dim=1)


def generate_even_odd_weights(seed: int = 0) -> WeightDict:
    """Deterministically generate initial weights for the 2 -> 4 -> 1 even/odd MLP."""
    cfg = even_odd_config()
    rng = np.random.default_rng(seed)
    return xavier_weights(cfg, rng=rng)


def gt_half_config() -> ModelConfig:
    """Return the tiny 1 -> 4 -> 1 MLP config (13 params) for 'x > 0.5'."""
    return ModelConfig(input_dim=1, hidden_dim=4, output_dim=1)


def generate_gt_half_weights(seed: int = 10) -> WeightDict:
    """Deterministically generate initial weights for the 1 -> 4 -> 1 'x > 0.5' MLP."""
    cfg = gt_half_config()
    rng = np.random.default_rng(seed)
    return xavier_weights(cfg, rng=rng)


def gt_half_same_config() -> ModelConfig:
    """Return the 2 -> 4 -> 1 MLP config (17 params) matching even_odd for 'x > 0.5'."""
    return ModelConfig(input_dim=2, hidden_dim=4, output_dim=1)


def generate_gt_half_same_weights(seed: int = 20) -> WeightDict:
    """Deterministically generate initial weights for the 2 -> 4 -> 1 'x > 0.5' MLP."""
    cfg = gt_half_same_config()
    rng = np.random.default_rng(seed)
    return xavier_weights(cfg, rng=rng)


def controller_config() -> ModelConfig:
    """Return the tiny 2 -> 2 -> 1 MLP config (9 params) for the routing controller."""
    return ModelConfig(input_dim=2, hidden_dim=2, output_dim=1)


def generate_controller_weights(seed: int = 30) -> WeightDict:
    """Deterministically generate initial weights for the 2 -> 2 -> 1 controller MLP."""
    cfg = controller_config()
    rng = np.random.default_rng(seed)
    return xavier_weights(cfg, rng=rng)


def xor_config() -> ModelConfig:
    """Return the tiny 3 -> 4 -> 1 MLP config (21 params) for 2-input XOR."""
    return ModelConfig(input_dim=3, hidden_dim=4, output_dim=1)


def generate_xor_weights(seed: int = 50) -> WeightDict:
    """Deterministically generate initial weights for the 3 -> 4 -> 1 XOR MLP."""
    cfg = xor_config()
    rng = np.random.default_rng(seed)
    return xavier_weights(cfg, rng=rng)


def xor_raw_config() -> ModelConfig:
    """Return the tiny 2 -> 4 -> 1 MLP config (17 params) for raw 2-input XOR."""
    return ModelConfig(input_dim=2, hidden_dim=4, output_dim=1)


def generate_xor_raw_weights(seed: int = 60) -> WeightDict:
    """Deterministically generate initial weights for the 2 -> 4 -> 1 raw XOR MLP."""
    cfg = xor_raw_config()
    rng = np.random.default_rng(seed)
    return xavier_weights(cfg, rng=rng)


def plant_water_config() -> ModelConfig:
    """Return the tiny 2 -> 4 -> 1 MLP config (17 params) for plant watering."""
    return ModelConfig(input_dim=2, hidden_dim=4, output_dim=1)


def generate_plant_water_weights(seed: int = 70) -> WeightDict:
    """Deterministically generate initial weights for the 2 -> 4 -> 1 plant-watering MLP."""
    cfg = plant_water_config()
    rng = np.random.default_rng(seed)
    return xavier_weights(cfg, rng=rng)


def needs_attention_config() -> ModelConfig:
    """Return the tiny 3 -> 4 -> 1 MLP config (21 params) for 'needs attention'."""
    return ModelConfig(input_dim=3, hidden_dim=4, output_dim=1)


def generate_needs_attention_weights(seed: int = 80) -> WeightDict:
    """Deterministically generate initial weights for the 3 -> 4 -> 1 needs-attention MLP."""
    cfg = needs_attention_config()
    rng = np.random.default_rng(seed)
    return xavier_weights(cfg, rng=rng)

