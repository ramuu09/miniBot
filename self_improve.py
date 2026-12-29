"""Iterative weight-space self-improvement loop for tiny minibots."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List

import numpy as np

from evaluator import EvalResult
from model import WeightDict
from weight_generator import perturb_weights


@dataclass(frozen=True)
class ImprovementConfig:
    """Hyperparameters for hill-climbing search in weight space."""

    steps: int = 100
    population_size: int = 12
    noise_scale: float = 0.15
    min_noise_scale: float = 0.01
    decay: float = 0.98
    seed: int = 42


@dataclass(frozen=True)
class StepRecord:
    """Per-step tracking record for the improvement loop."""

    step: int
    best_loss: float
    best_score: float
    noise_scale: float
    improved: bool


@dataclass(frozen=True)
class ImprovementResult:
    """Final weights and search history from self-improvement."""

    best_weights: WeightDict
    best_result: EvalResult
    history: List[StepRecord]


def run_improvement_loop(
    initial_weights: WeightDict,
    eval_fn: Callable[[WeightDict], EvalResult],
    config: ImprovementConfig | None = None,
    early_stop_fn: Callable[[WeightDict], bool] | None = None,
    early_stop_patience: int = 3,
) -> ImprovementResult:
    """Propose perturbed candidate weights and keep improvements."""
    cfg = config if config is not None else ImprovementConfig()
    rng = np.random.default_rng(cfg.seed)

    best_weights = {name: arr.copy() for name, arr in initial_weights.items()}
    best_result = eval_fn(best_weights)
    noise_scale = cfg.noise_scale
    history: List[StepRecord] = []
    consecutive_hits = 0

    for step in range(1, cfg.steps + 1):
        improved = False
        for _ in range(cfg.population_size):
            candidate = perturb_weights(best_weights, noise_scale=noise_scale, rng=rng)
            result = eval_fn(candidate)
            if result.score > best_result.score:
                best_weights = candidate
                best_result = result
                improved = True

        history.append(
            StepRecord(
                step=step,
                best_loss=best_result.loss,
                best_score=best_result.score,
                noise_scale=noise_scale,
                improved=improved,
            )
        )
        noise_scale = max(cfg.min_noise_scale, noise_scale * cfg.decay)

        if early_stop_fn is not None:
            if early_stop_fn(best_weights):
                consecutive_hits += 1
                if consecutive_hits >= early_stop_patience:
                    break
            else:
                consecutive_hits = 0

    return ImprovementResult(
        best_weights=best_weights,
        best_result=best_result,
        history=history,
    )


def self_improve_even_odd(
    initial_weights: WeightDict,
    eval_fn: Callable[[WeightDict], float] | None = None,
    max_cycles: int = 5,
    noise_scale: float = 0.5,
    seed: int = 0,
) -> tuple[WeightDict, float]:
    """Run up to max_cycles of perturb-and-keep self-improvement on accuracy."""
    from evaluator import evaluate_even_odd

    score_fn = eval_fn if eval_fn is not None else evaluate_even_odd
    rng = np.random.default_rng(seed)

    current_weights = {name: arr.copy() for name, arr in initial_weights.items()}
    current_score = score_fn(current_weights)

    for cycle in range(1, max_cycles + 1):
        if current_score >= 1.0:
            print(f"Cycle {cycle}/{max_cycles} | accuracy={current_score:.2f} (target reached)")
            break

        candidate = perturb_weights(current_weights, noise_scale=noise_scale, rng=rng)
        candidate_score = score_fn(candidate)

        if candidate_score > current_score:
            current_weights = candidate
            current_score = candidate_score
            status = "kept"
        else:
            status = "rejected"

        print(
            f"Cycle {cycle}/{max_cycles} | "
            f"candidate={candidate_score:.2f} | "
            f"accuracy={current_score:.2f} ({status})"
        )

    return current_weights, current_score

