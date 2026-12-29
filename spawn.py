"""On-demand specialist minibot spawner (2 -> 4 -> 1 architecture)."""

from __future__ import annotations

from typing import Callable

import numpy as np

from evaluator import EvalResult, mse_loss
from model import ModelConfig, WeightDict, forward_sigmoid
from self_improve import ImprovementConfig, run_improvement_loop
from weight_generator import xavier_weights
from weight_writer import save_minibot


def spawn_specialist(
    task_name: str,
    feature_fn: Callable[[float | np.ndarray], np.ndarray],
    target_fn: Callable[[np.ndarray], np.ndarray],
    steps: int = 100,
    population_size: int = 16,
    noise_scale: float = 0.15,
    seed: int = 42,
    sample_xs: np.ndarray | None = None,
) -> tuple[float, WeightDict]:
    """Create, improve, and save a fresh 2->4->1 specialist minibot on demand.

    Returns (final_hard_accuracy, best_weights).
    """
    config = ModelConfig(input_dim=2, hidden_dim=4, output_dim=1)
    config.validate()

    rng = np.random.default_rng(seed)
    initial_weights = xavier_weights(config, rng=rng)

    xs = (
        np.asarray(sample_xs, dtype=np.float64).ravel()
        if sample_xs is not None
        else np.linspace(-4.0, 4.0, 20, dtype=np.float64)
    )
    inputs = np.asarray(feature_fn(xs), dtype=np.float64)
    targets = np.asarray(target_fn(xs), dtype=np.float64).ravel()
    target_ints = targets.astype(int)

    def soft_eval(weights: WeightDict) -> EvalResult:
        probs = forward_sigmoid(weights, inputs).ravel()
        loss = mse_loss(probs, targets)
        return EvalResult(loss=loss, score=-loss)

    def hard_eval(weights: WeightDict) -> float:
        probs = forward_sigmoid(weights, inputs).ravel()
        preds = (probs >= 0.5).astype(int)
        return float(np.mean(preds == target_ints))

    loop_config = ImprovementConfig(
        steps=steps,
        population_size=population_size,
        noise_scale=noise_scale,
        min_noise_scale=0.01,
        decay=0.985,
        seed=seed,
    )
    outcome = run_improvement_loop(
        initial_weights=initial_weights,
        eval_fn=soft_eval,
        config=loop_config,
    )

    best_weights = outcome.best_weights
    final_accuracy = hard_eval(best_weights)

    save_minibot(
        best_weights,
        weights_path=f"minibots/{task_name}.npy",
        task_name=task_name,
        accuracy=final_accuracy,
    )
    return final_accuracy, best_weights
