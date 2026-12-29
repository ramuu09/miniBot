"""Entry point for running a minimal weight-space minibot self-improvement cycle."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from evaluator import evaluate, make_default_task
from self_improve import ImprovementConfig, run_improvement_loop
from weight_writer import init_weights, load_weights, save_weights


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a weight-space self-improvement loop for miniBot."
    )
    parser.add_argument("--input-dim", type=int, default=4)
    parser.add_argument("--hidden-dim", type=int, default=16)
    parser.add_argument("--output-dim", type=int, default=2)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--population", type=int, default=12)
    parser.add_argument("--noise", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--load", type=Path, default=None, help="Load initial weights (.npz).")
    parser.add_argument("--save", type=Path, default=None, help="Save best weights (.npz).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    inputs, targets = make_default_task(
        input_dim=args.input_dim,
        output_dim=args.output_dim,
        num_samples=args.samples,
        rng=rng,
    )

    if args.load is not None:
        weights = load_weights(args.load)
        print(f"Loaded initial weights from {args.load}")
    else:
        weights = init_weights(
            input_dim=args.input_dim,
            hidden_dim=args.hidden_dim,
            output_dim=args.output_dim,
            rng=rng,
        )

    baseline = evaluate(weights, inputs, targets)
    print(f"Baseline  | loss={baseline.loss:.6f} score={baseline.score:.6f}")

    config = ImprovementConfig(
        steps=args.steps,
        population_size=args.population,
        noise_scale=args.noise,
        seed=args.seed,
    )
    outcome = run_improvement_loop(
        initial_weights=weights,
        eval_fn=lambda w: evaluate(w, inputs, targets),
        config=config,
    )

    print(
        f"Final     | loss={outcome.best_result.loss:.6f} "
        f"score={outcome.best_result.score:.6f} "
        f"(steps={len(outcome.history)}, "
        f"improvements={sum(r.improved for r in outcome.history)})"
    )

    if args.save is not None:
        saved_path = save_weights(outcome.best_weights, args.save)
        print(f"Saved best weights to {saved_path}")


if __name__ == "__main__":
    main()
