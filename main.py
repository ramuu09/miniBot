"""CLI entry point for the tiny weight-space even/odd minibot."""

from __future__ import annotations

import argparse

from evaluator import EvalResult, evaluate_even_odd
from model import WeightDict, count_parameters
from self_improve import ImprovementConfig, run_improvement_loop
from weight_generator import even_odd_config, generate_even_odd_weights
from weight_writer import load_minibot_weights, merge_minibots, save_minibot


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the 1->4->1 even/odd minibot with run_improvement_loop and merge demo."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Fixed seed for deterministic weight generation and improvement.",
    )
    return parser.parse_args()


def evaluate_even_odd_result(weights: WeightDict) -> EvalResult:
    """Adapt evaluate_even_odd accuracy (0..1) into an EvalResult for run_improvement_loop."""
    accuracy = evaluate_even_odd(weights)
    return EvalResult(loss=1.0 - accuracy, score=accuracy)


def run_merge_demo(seed_a: int = 1, seed_b: int = 2) -> None:
    """Generate two even/odd minibots, merge them (alpha=0.5), evaluate, and save."""
    print("\nMerge demo:")
    weights_a = generate_even_odd_weights(seed=seed_a)
    weights_b = generate_even_odd_weights(seed=seed_b)

    acc_a = evaluate_even_odd(weights_a)
    acc_b = evaluate_even_odd(weights_b)
    merged = merge_minibots(weights_a, weights_b, alpha=0.5)
    merged_acc = evaluate_even_odd(merged)

    print(
        f"  Bot A (seed={seed_a}): accuracy={acc_a:.2f} ({int(round(acc_a * 20))}/20)"
    )
    print(
        f"  Bot B (seed={seed_b}): accuracy={acc_b:.2f} ({int(round(acc_b * 20))}/20)"
    )
    print(
        f"  Merged (alpha=0.5): accuracy={merged_acc:.2f} "
        f"({int(round(merged_acc * 20))}/20)"
    )

    merged_path, merged_meta_path = save_minibot(
        merged,
        weights_path="minibots/even_odd_merged.npy",
        task_name="even_odd_merged",
        accuracy=merged_acc,
    )
    print(f"  Saved merged weights to {merged_path}")
    print(f"  Saved merged metadata to {merged_meta_path}")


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

    loop_config = ImprovementConfig(
        steps=80,
        population_size=16,
        noise_scale=0.15,
        min_noise_scale=0.01,
        decay=0.985,
        seed=args.seed,
    )
    print(
        f"Running run_improvement_loop "
        f"(steps={loop_config.steps}, population_size={loop_config.population_size}, "
        f"noise_scale={loop_config.noise_scale}, min_noise_scale={loop_config.min_noise_scale}, "
        f"decay={loop_config.decay}, seed={loop_config.seed}):"
    )
    outcome = run_improvement_loop(
        initial_weights=weights,
        eval_fn=evaluate_even_odd_result,
        config=loop_config,
    )
    improved_weights = outcome.best_weights
    final_accuracy = outcome.best_result.score

    print("Progress (every 10 steps):")
    for record in outcome.history:
        if record.step % 10 == 0:
            print(
                f"  Step {record.step:>2}/{loop_config.steps} | "
                f"accuracy={record.best_score:.2f} | improved={record.improved}"
            )

    print(
        f"Final accuracy (0-19): {final_accuracy:.2f} "
        f"({int(round(final_accuracy * 20))}/20)"
    )
    print("Last 5 steps:")
    for record in outcome.history[-5:]:
        print(
            f"  Step {record.step:>2}/{loop_config.steps} | "
            f"score={record.best_score:.2f} | improved={record.improved}"
        )

    weights_path, meta_path = save_minibot(
        improved_weights,
        weights_path="minibots/even_odd.npy",
        task_name="even_odd",
        accuracy=final_accuracy,
    )
    print(f"Saved weights to {weights_path}")
    print(f"Saved metadata to {meta_path}")

    reloaded_weights = load_minibot_weights(weights_path)
    reloaded_accuracy = evaluate_even_odd(reloaded_weights)
    print(
        f"Reloaded accuracy (0-19): {reloaded_accuracy:.2f} "
        f"({int(round(reloaded_accuracy * 20))}/20)"
    )

    run_merge_demo(seed_a=args.seed + 1, seed_b=args.seed + 2)


if __name__ == "__main__":
    main()
