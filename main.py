"""CLI entry point for tiny weight-space minibots (< 5,000 parameters)."""

from __future__ import annotations

import argparse

import numpy as np

from evaluator import evaluate, make_default_task
from model import ModelConfig, count_parameters
from self_improve import ImprovementConfig, run_improvement_loop
from weight_generator import normal_weights, xavier_weights, zeros_weights


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a tiny weight-space minibot self-improvement loop."
    )
    parser.add_argument("--input-dim", type=int, default=8)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--output-dim", type=int, default=2)
    parser.add_argument(
        "--init",
        choices=("xavier", "normal", "zeros"),
        default="xavier",
        help="Weight initialization strategy.",
    )
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--population", type=int, default=12)
    parser.add_argument("--noise", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    model_cfg = ModelConfig(
        input_dim=args.input_dim,
        hidden_dim=args.hidden_dim,
        output_dim=args.output_dim,
    )
    model_cfg.validate()

    inputs, targets = make_default_task(
        input_dim=model_cfg.input_dim,
        output_dim=model_cfg.output_dim,
        num_samples=args.samples,
        rng=rng,
    )

    if args.init == "xavier":
        weights = xavier_weights(model_cfg, rng=rng)
    elif args.init == "normal":
        weights = normal_weights(model_cfg, rng=rng)
    else:
        weights = zeros_weights(model_cfg)

    print(
        f"Model     | {model_cfg.input_dim}->{model_cfg.hidden_dim}->{model_cfg.output_dim} "
        f"params={count_parameters(weights)} init={args.init}"
    )

    baseline = evaluate(weights, inputs, targets)
    print(f"Baseline  | loss={baseline.loss:.6f} score={baseline.score:.6f}")

    loop_cfg = ImprovementConfig(
        steps=args.steps,
        population_size=args.population,
        noise_scale=args.noise,
        seed=args.seed,
    )
    outcome = run_improvement_loop(
        initial_weights=weights,
        eval_fn=lambda w: evaluate(w, inputs, targets),
        config=loop_cfg,
    )

    print(
        f"Final     | loss={outcome.best_result.loss:.6f} "
        f"score={outcome.best_result.score:.6f} "
        f"(steps={len(outcome.history)}, "
        f"improvements={sum(r.improved for r in outcome.history)})"
    )


if __name__ == "__main__":
    main()
