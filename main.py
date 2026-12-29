"""CLI entry point for the tiny weight-space even/odd minibot."""

from __future__ import annotations

import argparse

from evaluator import evaluate_even_odd
from model import count_parameters
from self_improve import self_improve_even_odd
from weight_generator import even_odd_config, generate_even_odd_weights


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load deterministic initial weights for the 1->4->1 even/odd minibot."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Fixed seed for deterministic weight generation.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = even_odd_config()
    config.validate()

    weights = generate_even_odd_weights(seed=args.seed)

    print(
        f"Even/Odd Model | {config.input_dim}->{config.hidden_dim}->{config.output_dim} "
        f"(params={count_parameters(weights)}, seed={args.seed})"
    )
    print("Initial weight shapes:")
    for name, array in weights.items():
        print(f"  {name}: {array.shape} (dtype={array.dtype})")

    accuracy = evaluate_even_odd(weights)
    print(f"Initial accuracy (0-19): {accuracy:.2f} ({int(round(accuracy * 20))}/20)")

    print("Running self-improvement loop (max 5 cycles):")
    improved_weights, final_accuracy = self_improve_even_odd(
        weights,
        eval_fn=evaluate_even_odd,
        max_cycles=5,
        seed=args.seed,
    )
    del improved_weights
    print(
        f"Final accuracy (0-19): {final_accuracy:.2f} "
        f"({int(round(final_accuracy * 20))}/20)"
    )


if __name__ == "__main__":
    main()
