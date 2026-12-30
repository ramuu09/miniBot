"""CLI entry point for tiny weight-space minibots (even/odd and x > 0.5)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from composition import (
    ROUTE_THRESHOLD,
    assemble,
    evaluate_assembled,
    evaluate_composed,
    evaluate_ensemble,
    route_with_info,
    save_assembly_metadata,
    save_composition_metadata,
)
from direct_weight_writer import compare_duration_bots, run_direct_duration_validation
from evaluator import (
    EvalResult,
    evaluate_controller,
    evaluate_controller_soft,
    evaluate_even_odd,
    evaluate_even_odd_soft,
    evaluate_gt_half,
    evaluate_gt_half_same,
    evaluate_gt_half_same_soft,
    evaluate_gt_half_soft,
    evaluate_needs_attention,
    evaluate_needs_attention_soft,
    evaluate_plant_water,
    evaluate_plant_water_soft,
    evaluate_xor,
    evaluate_xor_raw,
    evaluate_xor_raw_soft,
    evaluate_xor_soft,
)
from model import (
    WeightDict,
    count_parameters,
    feature_needs_attention,
    feature_plant_water,
    feature_xor,
    feature_xor_raw,
    forward_sigmoid,
)
from registry import list_bots, load_bot
from self_improve import ImprovementConfig, run_improvement_loop
from spawn import spawn_specialist
from tts_audio import save_wav, sequence_to_audio
from tts_fragments import FRAGMENT_LIBRARY, render_with_fragments
from tts_swarm import compose_tts, run_tts_demo, train_tts_swarm, train_voice_specialists
from weight_generator import (
    controller_config,
    even_odd_config,
    generate_controller_weights,
    generate_even_odd_weights,
    generate_gt_half_same_weights,
    generate_gt_half_weights,
    generate_needs_attention_weights,
    generate_plant_water_weights,
    generate_xor_raw_weights,
    generate_xor_weights,
    gt_half_config,
    gt_half_same_config,
    needs_attention_config,
    plant_water_config,
    xor_config,
    xor_raw_config,
)
from weight_writer import (
    load_minibot_weights,
    merge_minibots,
    merge_selected_layers,
    save_minibot,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run soft-scored self-improvement for even/odd and x > 0.5 minibots."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Fixed seed for deterministic weight generation and improvement.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=ROUTE_THRESHOLD,
        help="Routing threshold for composition (abs(x) > threshold -> even_odd).",
    )
    return parser.parse_args()


def run_with_soft_search(
    weights: WeightDict,
    soft_eval_fn,
    hard_eval_fn,
    loop_config: ImprovementConfig,
    early_stop_hard_threshold: float | None = None,
    early_stop_patience: int = 3,
    print_every: int = 10,
) -> tuple[WeightDict, EvalResult, float]:
    """Run run_improvement_loop on a soft evaluator and print progress every print_every steps."""
    best_state = {"soft": float("-inf"), "hard": 0.0}
    hard_by_soft: dict[float, float] = {}

    def tracked_soft_eval(candidate: WeightDict) -> EvalResult:
        res = soft_eval_fn(candidate)
        if res.score > best_state["soft"]:
            best_state["soft"] = res.score
            best_state["hard"] = hard_eval_fn(candidate)
        hard_by_soft[res.score] = best_state["hard"]
        return res

    early_stop_fn = None
    if early_stop_hard_threshold is not None:
        early_stop_fn = lambda w: hard_eval_fn(w) >= early_stop_hard_threshold

    outcome = run_improvement_loop(
        initial_weights=weights,
        eval_fn=tracked_soft_eval,
        config=loop_config,
        early_stop_fn=early_stop_fn,
        early_stop_patience=early_stop_patience,
    )

    print(f"Progress (every {print_every} steps):")
    for record in outcome.history:
        if record.step % print_every == 0:
            hard_acc = hard_by_soft.get(record.best_score, best_state["hard"])
            print(
                f"  Step {record.step:>3}/{loop_config.steps} | "
                f"soft={record.best_score:.6f} | "
                f"hard_acc={hard_acc:.2f} | "
                f"improved={record.improved}"
            )

    if len(outcome.history) < loop_config.steps:
        print(
            f"  Early-stopped at step {len(outcome.history)}/{loop_config.steps} "
            f"(hard_acc >= {early_stop_hard_threshold:.2f} for {early_stop_patience} consecutive checks)."
        )

    final_hard = hard_eval_fn(outcome.best_weights)
    return outcome.best_weights, outcome.best_result, final_hard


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

    # --- Task 1: Even/Odd (stronger budget + early stop) ---
    eo_config = even_odd_config()
    eo_config.validate()
    eo_weights = generate_even_odd_weights(seed=args.seed)

    print(
        f"Even/Odd Model | {eo_config.input_dim}->{eo_config.hidden_dim}->{eo_config.output_dim} "
        f"(params={count_parameters(eo_weights)}, seed={args.seed})"
    )
    print("Initial weight shapes:")
    for name, array in eo_weights.items():
        print(f"  {name}: {array.shape} (dtype={array.dtype})")

    eo_init_soft = evaluate_even_odd_soft(eo_weights)
    eo_init_hard = evaluate_even_odd(eo_weights)
    print(
        f"Initial | soft={eo_init_soft.score:.6f} | "
        f"hard_acc={eo_init_hard:.2f} ({int(round(eo_init_hard * 20))}/20)"
    )

    eo_loop_config = ImprovementConfig(
        steps=200,
        population_size=24,
        noise_scale=0.12,
        min_noise_scale=0.01,
        decay=0.985,
        seed=args.seed,
    )
    print(
        f"Running even/odd soft search "
        f"(steps={eo_loop_config.steps}, population_size={eo_loop_config.population_size}, "
        f"noise_scale={eo_loop_config.noise_scale}, decay={eo_loop_config.decay}, seed={eo_loop_config.seed}):"
    )
    eo_best, eo_best_soft, eo_best_hard = run_with_soft_search(
        eo_weights,
        soft_eval_fn=evaluate_even_odd_soft,
        hard_eval_fn=evaluate_even_odd,
        loop_config=eo_loop_config,
        early_stop_hard_threshold=0.90,
        early_stop_patience=3,
    )
    print(
        f"Final even/odd hard accuracy (0-19): {eo_best_hard:.2f} "
        f"({int(round(eo_best_hard * 20))}/20) | soft={eo_best_soft.score:.6f}"
    )

    eo_path, eo_meta_path = save_minibot(
        eo_best,
        weights_path="minibots/even_odd.npy",
        task_name="even_odd",
        accuracy=eo_best_hard,
    )
    print(f"Saved weights to {eo_path}")
    print(f"Saved metadata to {eo_meta_path}")

    reloaded_eo = load_minibot_weights(eo_path)
    reloaded_acc = evaluate_even_odd(reloaded_eo)
    print(
        f"Reloaded hard_acc (0-19): {reloaded_acc:.2f} "
        f"({int(round(reloaded_acc * 20))}/20)"
    )

    # --- Task 2: Greater Than 0.5 ---
    print("\nSecond task (x > 0.5):")
    gt_config = gt_half_config()
    gt_config.validate()
    gt_seed = args.seed + 10
    gt_weights = generate_gt_half_weights(seed=gt_seed)
    print(
        f"GT-0.5 Model | {gt_config.input_dim}->{gt_config.hidden_dim}->{gt_config.output_dim} "
        f"(params={count_parameters(gt_weights)}, seed={gt_seed})"
    )
    gt_init_soft = evaluate_gt_half_soft(gt_weights)
    gt_init_hard = evaluate_gt_half(gt_weights)
    print(
        f"Initial | soft={gt_init_soft.score:.6f} | "
        f"hard_acc={gt_init_hard:.2f} ({int(round(gt_init_hard * 20))}/20)"
    )

    gt_loop_config = ImprovementConfig(
        steps=80,
        population_size=16,
        noise_scale=0.15,
        min_noise_scale=0.01,
        decay=0.985,
        seed=gt_seed,
    )
    gt_best, gt_best_soft, gt_best_hard = run_with_soft_search(
        gt_weights,
        soft_eval_fn=evaluate_gt_half_soft,
        hard_eval_fn=evaluate_gt_half,
        loop_config=gt_loop_config,
    )
    print(
        f"Final   | soft={gt_best_soft.score:.6f} | "
        f"hard_acc={gt_best_hard:.2f} ({int(round(gt_best_hard * 20))}/20)"
    )

    gt_path, gt_meta_path = save_minibot(
        gt_best,
        weights_path="minibots/second_task.npy",
        task_name="gt_half",
        accuracy=gt_best_hard,
    )
    print(f"Saved weights to {gt_path}")
    print(f"Saved metadata to {gt_meta_path}")

    # --- Task 2 (same architecture): Greater Than 0.5 (2 -> 4 -> 1) ---
    print("\nSecond task same-architecture (x > 0.5, 2->4->1):")
    gt_same_cfg = gt_half_same_config()
    gt_same_cfg.validate()
    gt_same_seed = args.seed + 20
    gt_same_weights = generate_gt_half_same_weights(seed=gt_same_seed)
    print(
        f"GT-0.5 Same Model | {gt_same_cfg.input_dim}->{gt_same_cfg.hidden_dim}->{gt_same_cfg.output_dim} "
        f"(params={count_parameters(gt_same_weights)}, seed={gt_same_seed})"
    )
    gt_same_init_soft = evaluate_gt_half_same_soft(gt_same_weights)
    gt_same_init_hard = evaluate_gt_half_same(gt_same_weights)
    print(
        f"Initial | soft={gt_same_init_soft.score:.6f} | "
        f"hard_acc={gt_same_init_hard:.2f} ({int(round(gt_same_init_hard * 20))}/20)"
    )

    gt_same_loop_cfg = ImprovementConfig(
        steps=80,
        population_size=16,
        noise_scale=0.15,
        min_noise_scale=0.01,
        decay=0.985,
        seed=gt_same_seed,
    )
    gt_same_best, gt_same_best_soft, gt_same_best_hard = run_with_soft_search(
        gt_same_weights,
        soft_eval_fn=evaluate_gt_half_same_soft,
        hard_eval_fn=evaluate_gt_half_same,
        loop_config=gt_same_loop_cfg,
    )
    print(
        f"Final   | soft={gt_same_best_soft.score:.6f} | "
        f"hard_acc={gt_same_best_hard:.2f} ({int(round(gt_same_best_hard * 20))}/20)"
    )

    gt_same_path, gt_same_meta_path = save_minibot(
        gt_same_best,
        weights_path="minibots/gt_half_same.npy",
        task_name="gt_half_same",
        accuracy=gt_same_best_hard,
    )
    print(f"Saved weights to {gt_same_path}")
    print(f"Saved metadata to {gt_same_meta_path}")

    # --- Task 3: Tiny controller (2 -> 2 -> 1, 9 params) ---
    print("\nController task (prefer even_odd when abs(x) > threshold, 2->2->1):")
    ctrl_cfg = controller_config()
    ctrl_cfg.validate()
    ctrl_seed = args.seed + 30
    ctrl_weights = generate_controller_weights(seed=ctrl_seed)
    print(
        f"Controller Model | {ctrl_cfg.input_dim}->{ctrl_cfg.hidden_dim}->{ctrl_cfg.output_dim} "
        f"(params={count_parameters(ctrl_weights)}, seed={ctrl_seed})"
    )
    ctrl_init_soft = evaluate_controller_soft(ctrl_weights, threshold=args.threshold)
    ctrl_init_hard = evaluate_controller(ctrl_weights, threshold=args.threshold)
    print(
        f"Initial | soft={ctrl_init_soft.score:.6f} | "
        f"hard_acc={ctrl_init_hard:.2f} ({int(round(ctrl_init_hard * 20))}/20)"
    )

    ctrl_loop_cfg = ImprovementConfig(
        steps=100,
        population_size=16,
        noise_scale=0.15,
        min_noise_scale=0.01,
        decay=0.985,
        seed=ctrl_seed,
    )
    ctrl_best, ctrl_best_soft, ctrl_best_hard = run_with_soft_search(
        ctrl_weights,
        soft_eval_fn=lambda w: evaluate_controller_soft(w, threshold=args.threshold),
        hard_eval_fn=lambda w: evaluate_controller(w, threshold=args.threshold),
        loop_config=ctrl_loop_cfg,
    )
    print(
        f"Final   | soft={ctrl_best_soft.score:.6f} | "
        f"hard_acc={ctrl_best_hard:.2f} ({int(round(ctrl_best_hard * 20))}/20)"
    )

    ctrl_path, ctrl_meta_path = save_minibot(
        ctrl_best,
        weights_path="minibots/controller.npy",
        task_name="controller",
        accuracy=ctrl_best_hard,
    )
    print(f"Saved weights to {ctrl_path}")
    print(f"Saved metadata to {ctrl_meta_path}")

    # --- Registry listing ---
    print("\nMinibot registry (minibots/):")
    for entry in list_bots():
        print(
            f"  - {entry['name']:<16} | task={entry['task']:<16} | "
            f"acc={entry['accuracy']} | weights={entry['weights_path']}"
        )

    # --- Composition demo ---
    print(
        f"\nComposition demo (load saved bots & route with threshold abs(x) > {args.threshold:g}):"
    )
    loaded_eo = load_bot("even_odd")
    loaded_gt_same = load_bot("gt_half_same")
    loaded_ctrl = load_bot("controller")
    for sample_x in (0.2, 0.5, 0.8, 6.0, 11.0, -8.0):
        chosen, output = route_with_info(
            loaded_eo,
            loaded_gt_same,
            sample_x,
            threshold=args.threshold,
        )
        pred = int(output >= 0.5)
        print(f"  x={sample_x:>5.1f} -> bot={chosen:<8} | sigmoid={output:.4f} | pred={pred}")

    composed_acc = evaluate_composed(
        loaded_eo,
        loaded_gt_same,
        threshold=args.threshold,
    )
    print(
        f"Composed accuracy (20 balanced points): {composed_acc:.2f} "
        f"({int(round(composed_acc * 20))}/20)"
    )

    # --- Dynamic 3-bot assembly demo ---
    print("\nDynamic assembly demo (controller blends even_odd and gt_half_same):")
    sample_points = (-12.0, -6.0, -1.0, 0.2, 0.5, 0.8, 3.0, 6.0, 11.0, 16.0)
    for sample_x in sample_points:
        blended_out, preferred = assemble(
            loaded_ctrl,
            loaded_eo,
            loaded_gt_same,
            sample_x,
            threshold=args.threshold,
        )
        pred = int(blended_out >= 0.5)
        print(
            f"  x={sample_x:>5.1f} -> prefer={preferred:<8} | "
            f"output={blended_out:.4f} | pred={pred}"
        )

    assembled_acc = evaluate_assembled(
        loaded_ctrl,
        loaded_eo,
        loaded_gt_same,
        threshold=args.threshold,
    )
    print(
        f"Assembled accuracy (20 balanced points): {assembled_acc:.2f} "
        f"({int(round(assembled_acc * 20))}/20)"
    )
    assembled_meta = save_assembly_metadata(
        path="minibots/assembled.json",
        threshold=args.threshold,
        controller_accuracy=ctrl_best_hard,
        assembled_accuracy=assembled_acc,
        even_odd_accuracy=eo_best_hard,
        gt_half_accuracy=gt_same_best_hard,
    )
    print(f"Saved assembly metadata to {assembled_meta}")

    # --- Safe layer-wise merge (same 2->4->1 architecture) ---
    print("\nSafe layer-wise merge (even_odd + gt_half_same, layers W1, b1, alpha=0.5):")
    hybrid = merge_selected_layers(loaded_eo, loaded_gt_same, ("W1", "b1"), alpha=0.5)
    hybrid_eo_acc = evaluate_even_odd(hybrid)
    hybrid_gt_acc = evaluate_gt_half_same(hybrid)

    print(
        f"  Hybrid on even_odd    : {hybrid_eo_acc:.2f} ({int(round(hybrid_eo_acc * 20))}/20)"
    )
    print(
        f"  Hybrid on gt_half_same: {hybrid_gt_acc:.2f} ({int(round(hybrid_gt_acc * 20))}/20)"
    )

    hybrid_path, hybrid_meta_path = save_minibot(
        hybrid,
        weights_path="minibots/hybrid_layer1.npy",
        task_name="hybrid_layer1",
        accuracy=0.5 * (hybrid_eo_acc + hybrid_gt_acc),
    )
    print(f"  Saved hybrid weights to {hybrid_path}")
    print(f"  Saved hybrid metadata to {hybrid_meta_path}")

    # --- Output-level ensemble ---
    ensemble_acc = evaluate_ensemble(
        loaded_eo,
        loaded_gt_same,
        alpha=0.5,
        threshold=args.threshold,
    )
    print(
        f"\nOutput ensemble (alpha=0.5, 20 balanced points): {ensemble_acc:.2f} "
        f"({int(round(ensemble_acc * 20))}/20)"
    )

    hybrid_summary = {
        "weights_path": str(hybrid_path),
        "merged_layers": ["W1", "b1"],
        "alpha": 0.5,
        "even_odd_accuracy": float(hybrid_eo_acc),
        "gt_half_same_accuracy": float(hybrid_gt_acc),
        "ensemble_accuracy": float(ensemble_acc),
    }

    composed_meta = save_composition_metadata(
        path="minibots/composed.json",
        threshold=args.threshold,
        accuracy=composed_acc,
        even_odd_accuracy=eo_best_hard,
        gt_half_accuracy=gt_same_best_hard,
        hybrid_summary=hybrid_summary,
    )
    print(f"Saved composition metadata to {composed_meta}")

    # --- On-demand specialist spawner demo ---
    print("\nSpawner demo (on-demand 2->4->1 specialist for 'abs(x) > 2'):")
    spawn_acc, spawned_weights = spawn_specialist(
        task_name="abs_gt_2",
        feature_fn=lambda x: np.column_stack([np.abs(x), np.zeros_like(x)]),
        target_fn=lambda x: (np.abs(x) > 2.0).astype(np.float64),
        steps=100,
        seed=args.seed + 40,
    )
    print(
        f"  Spawned 'abs_gt_2' (params={count_parameters(spawned_weights)}): "
        f"accuracy={spawn_acc:.2f} ({int(round(spawn_acc * 20))}/20)"
    )
    print("  Saved weights to minibots/abs_gt_2.npy")
    print("  Saved metadata to minibots/abs_gt_2.json")

    print("\nRefreshed minibot registry (minibots/):")
    for entry in list_bots():
        print(
            f"  - {entry['name']:<16} | task={entry['task']:<16} | "
            f"acc={entry['accuracy']} | weights={entry['weights_path']}"
        )

    # --- Task 4: Harder 2-input XOR specialist (3 -> 4 -> 1, 21 params) ---
    print("\nXOR task (2-input XOR with [x1, x2, x1*x2] features, 3->4->1):")
    xor_cfg = xor_config()
    xor_cfg.validate()
    xor_seed = args.seed + 50
    xor_weights = generate_xor_weights(seed=xor_seed)
    print(
        f"XOR Model | {xor_cfg.input_dim}->{xor_cfg.hidden_dim}->{xor_cfg.output_dim} "
        f"(params={count_parameters(xor_weights)}, seed={xor_seed})"
    )
    xor_init_soft = evaluate_xor_soft(xor_weights)
    xor_init_hard = evaluate_xor(xor_weights)
    print(
        f"Initial | soft={xor_init_soft.score:.6f} | "
        f"hard_acc={xor_init_hard:.2f} ({int(round(xor_init_hard * 4))}/4)"
    )

    xor_loop_cfg = ImprovementConfig(
        steps=150,
        population_size=20,
        noise_scale=0.1,
        min_noise_scale=0.01,
        decay=0.985,
        seed=xor_seed,
    )
    xor_best, xor_best_soft, xor_best_hard = run_with_soft_search(
        xor_weights,
        soft_eval_fn=evaluate_xor_soft,
        hard_eval_fn=evaluate_xor,
        loop_config=xor_loop_cfg,
        early_stop_hard_threshold=1.0,
        early_stop_patience=1,
    )
    print(
        f"Final   | soft={xor_best_soft.score:.6f} | "
        f"hard_acc={xor_best_hard:.2f} ({int(round(xor_best_hard * 4))}/4)"
    )

    xor_path, xor_meta_path = save_minibot(
        xor_best,
        weights_path="minibots/xor.npy",
        task_name="xor",
        accuracy=xor_best_hard,
    )
    print(f"Saved weights to {xor_path}")
    print(f"Saved metadata to {xor_meta_path}")

    print("XOR predictions:")
    xor_pairs = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=np.float64)
    xor_targets = [0, 1, 1, 0]
    xor_probs = forward_sigmoid(xor_best, feature_xor(xor_pairs)).ravel()
    for (x1, x2), prob, target in zip(xor_pairs, xor_probs, xor_targets):
        pred = int(prob >= 0.5)
        print(
            f"  ({int(x1)}, {int(x2)}) -> sigmoid={prob:.4f} | pred={pred} | target={target}"
        )

    print("\nRefreshed minibot registry (after XOR):")
    for entry in list_bots():
        print(
            f"  - {entry['name']:<16} | task={entry['task']:<16} | "
            f"acc={entry['accuracy']} | weights={entry['weights_path']}"
        )

    # --- Task 5: Harder XOR-raw specialist (raw [x1, x2], 2 -> 4 -> 1, 17 params) ---
    print("\nXOR-raw task (2-input XOR with raw [x1, x2] features, 2->4->1):")
    xor_raw_cfg = xor_raw_config()
    xor_raw_cfg.validate()
    xor_raw_seed = args.seed + 60
    xor_raw_weights = generate_xor_raw_weights(seed=xor_raw_seed)
    print(
        f"XOR-raw Model | {xor_raw_cfg.input_dim}->{xor_raw_cfg.hidden_dim}->{xor_raw_cfg.output_dim} "
        f"(params={count_parameters(xor_raw_weights)}, seed={xor_raw_seed})"
    )
    xor_raw_init_soft = evaluate_xor_raw_soft(xor_raw_weights)
    xor_raw_init_hard = evaluate_xor_raw(xor_raw_weights)
    print(
        f"Initial | soft={xor_raw_init_soft.score:.6f} | "
        f"hard_acc={xor_raw_init_hard:.2f} ({int(round(xor_raw_init_hard * 4))}/4)"
    )

    xor_raw_loop_cfg = ImprovementConfig(
        steps=400,
        population_size=32,
        noise_scale=0.08,
        min_noise_scale=0.01,
        decay=0.985,
        seed=xor_raw_seed,
    )
    xor_raw_best, xor_raw_best_soft, xor_raw_best_hard = run_with_soft_search(
        xor_raw_weights,
        soft_eval_fn=evaluate_xor_raw_soft,
        hard_eval_fn=evaluate_xor_raw,
        loop_config=xor_raw_loop_cfg,
        early_stop_hard_threshold=1.0,
        early_stop_patience=5,
        print_every=50,
    )
    print(
        f"Final   | soft={xor_raw_best_soft.score:.6f} | "
        f"hard_acc={xor_raw_best_hard:.2f} ({int(round(xor_raw_best_hard * 4))}/4)"
    )

    xor_raw_path, xor_raw_meta_path = save_minibot(
        xor_raw_best,
        weights_path="minibots/xor_raw.npy",
        task_name="xor_raw",
        accuracy=xor_raw_best_hard,
    )
    print(f"Saved weights to {xor_raw_path}")
    print(f"Saved metadata to {xor_raw_meta_path}")

    print("XOR-raw predictions:")
    xor_raw_probs = forward_sigmoid(xor_raw_best, feature_xor_raw(xor_pairs)).ravel()
    for (x1, x2), prob, target in zip(xor_pairs, xor_raw_probs, xor_targets):
        pred = int(prob >= 0.5)
        print(
            f"  ({int(x1)}, {int(x2)}) -> sigmoid={prob:.4f} | pred={pred} | target={target}"
        )

    print("\nRefreshed minibot registry (after XOR-raw):")
    for entry in list_bots():
        print(
            f"  - {entry['name']:<16} | task={entry['task']:<16} | "
            f"acc={entry['accuracy']} | weights={entry['weights_path']}"
        )

    # --- Task 6: Real-world plant-watering specialist (2 -> 4 -> 1, 17 params) ---
    print("\nPlant-watering task ([soil_moisture, hours_since_last_water], 2->4->1):")
    pw_cfg = plant_water_config()
    pw_cfg.validate()
    pw_seed = args.seed + 70
    pw_weights = generate_plant_water_weights(seed=pw_seed)
    print(
        f"Plant-Water Model | {pw_cfg.input_dim}->{pw_cfg.hidden_dim}->{pw_cfg.output_dim} "
        f"(params={count_parameters(pw_weights)}, seed={pw_seed})"
    )
    pw_init_soft = evaluate_plant_water_soft(pw_weights)
    pw_init_hard = evaluate_plant_water(pw_weights)
    print(
        f"Initial | soft={pw_init_soft.score:.6f} | "
        f"hard_acc={pw_init_hard:.2f} ({int(round(pw_init_hard * 20))}/20)"
    )

    pw_loop_cfg = ImprovementConfig(
        steps=200,
        population_size=24,
        noise_scale=0.1,
        min_noise_scale=0.01,
        decay=0.985,
        seed=pw_seed,
    )
    pw_best, pw_best_soft, pw_best_hard = run_with_soft_search(
        pw_weights,
        soft_eval_fn=evaluate_plant_water_soft,
        hard_eval_fn=evaluate_plant_water,
        loop_config=pw_loop_cfg,
        early_stop_hard_threshold=0.95,
        early_stop_patience=1,
        print_every=40,
    )
    print(
        f"Final   | soft={pw_best_soft.score:.6f} | "
        f"hard_acc={pw_best_hard:.2f} ({int(round(pw_best_hard * 20))}/20)"
    )

    pw_path, pw_meta_path = save_minibot(
        pw_best,
        weights_path="minibots/plant_water.npy",
        task_name="plant_water",
        accuracy=pw_best_hard,
    )
    print(f"Saved weights to {pw_path}")
    print(f"Saved metadata to {pw_meta_path}")

    print("Plant-watering predictions (5 example readings):")
    sample_readings = np.array(
        [
            [0.20, 0.30],  # dry soil -> water (1)
            [0.80, 0.20],  # moist & recent -> skip (0)
            [0.60, 0.85],  # moist but overdue -> water (1)
            [0.50, 0.45],  # moist & recent -> skip (0)
            [0.12, 0.90],  # dry & overdue -> water (1)
        ],
        dtype=np.float64,
    )
    sample_labels = ((sample_readings[:, 0] < 0.35) | (sample_readings[:, 1] > 0.7)).astype(int)
    sample_probs = forward_sigmoid(pw_best, feature_plant_water(sample_readings)).ravel()
    for (moist, hours), prob, target in zip(sample_readings, sample_probs, sample_labels):
        pred = int(prob >= 0.5)
        print(
            f"  moisture={moist:.2f}, hours={hours:.2f} -> "
            f"sigmoid={prob:.4f} | pred={pred} | target={target}"
        )

    print("\nRefreshed minibot registry (after plant_water):")
    for entry in list_bots():
        print(
            f"  - {entry['name']:<16} | task={entry['task']:<16} | "
            f"acc={entry['accuracy']} | weights={entry['weights_path']}"
        )

    # --- Task 7: Realistic 'needs attention' specialist (3 -> 4 -> 1, 21 params) ---
    print(
        "\nNeeds-attention task ([activity_drop, time_since_check, value_deviation], 3->4->1):"
    )
    na_cfg = needs_attention_config()
    na_cfg.validate()
    na_seed = args.seed + 80
    na_weights = generate_needs_attention_weights(seed=na_seed)
    print(
        f"Needs-Attention Model | {na_cfg.input_dim}->{na_cfg.hidden_dim}->{na_cfg.output_dim} "
        f"(params={count_parameters(na_weights)}, seed={na_seed})"
    )
    na_init_soft = evaluate_needs_attention_soft(na_weights)
    na_init_hard = evaluate_needs_attention(na_weights)
    print(
        f"Initial | soft={na_init_soft.score:.6f} | "
        f"hard_acc={na_init_hard:.2f} ({int(round(na_init_hard * 30))}/30)"
    )

    na_loop_cfg = ImprovementConfig(
        steps=250,
        population_size=24,
        noise_scale=0.09,
        min_noise_scale=0.01,
        decay=0.985,
        seed=na_seed,
    )
    na_best, na_best_soft, na_best_hard = run_with_soft_search(
        na_weights,
        soft_eval_fn=evaluate_needs_attention_soft,
        hard_eval_fn=evaluate_needs_attention,
        loop_config=na_loop_cfg,
        early_stop_hard_threshold=0.90,
        early_stop_patience=1,
        print_every=50,
    )
    print(
        f"Final   | soft={na_best_soft.score:.6f} | "
        f"hard_acc={na_best_hard:.2f} ({int(round(na_best_hard * 30))}/30)"
    )

    na_path, na_meta_path = save_minibot(
        na_best,
        weights_path="minibots/needs_attention.npy",
        task_name="needs_attention",
        accuracy=na_best_hard,
    )
    print(f"Saved weights to {na_path}")
    print(f"Saved metadata to {na_meta_path}")

    print("Needs-attention predictions (6 example readings):")
    sample_na = np.array(
        [
            [0.10, 0.15, 0.10],  # calm -> 0
            [0.75, 0.65, 0.30],  # high drop + overdue check -> 1
            [0.20, 0.25, 0.85],  # high deviation -> 1
            [0.52, 0.30, 0.58],  # both moderately high -> 1
            [0.35, 0.25, 0.20],  # normal -> 0
            [0.65, 0.20, 0.30],  # high drop but recent check & low dev -> 0
        ],
        dtype=np.float64,
    )
    ad, tc, vd = sample_na[:, 0], sample_na[:, 1], sample_na[:, 2]
    sample_na_labels = (
        ((ad > 0.6) & (tc > 0.4))
        | (vd > 0.75)
        | ((ad > 0.45) & (vd > 0.5))
    ).astype(int)
    sample_na_probs = forward_sigmoid(na_best, feature_needs_attention(sample_na)).ravel()
    for (a, t, d), prob, target in zip(sample_na, sample_na_probs, sample_na_labels):
        pred = int(prob >= 0.5)
        print(
            f"  drop={a:.2f}, time={t:.2f}, dev={d:.2f} -> "
            f"sigmoid={prob:.4f} | pred={pred} | target={target}"
        )

    print("\nRefreshed minibot registry (after needs_attention):")
    for entry in list_bots():
        print(
            f"  - {entry['name']:<16} | task={entry['task']:<16} | "
            f"acc={entry['accuracy']} | weights={entry['weights_path']}"
        )

    # --- Task 8: TTS-related bot swarm (char_type, duration, pitch; all 2->4->1) ---
    print("\nTTS bot swarm (char_type, duration, pitch; all 2->4->1):")
    tts_paths = [Path(f"minibots/{n}.npy") for n in ("char_type", "duration", "pitch")]
    if all(p.exists() for p in tts_paths):
        print("  Reusing existing saved char_type, duration, and pitch specialists.")
    else:
        tts_results = train_tts_swarm(steps=150, population_size=20, seed=args.seed + 90)
        for bot_name in ("char_type", "duration", "pitch"):
            bot_weights, metric, soft_score = tts_results[bot_name]
            print(
                f"  Trained '{bot_name:<9}' (params={count_parameters(bot_weights)}): "
                f"metric={metric:.4f} | soft={soft_score:.6f} -> minibots/{bot_name}.npy"
            )

    char_bot = load_bot("char_type")
    dur_bot = load_bot("duration")
    pitch_bot = load_bot("pitch")
    print("TTS composer demo:")
    run_tts_demo(("hello", "bot", "swarm"), char_bot=char_bot, dur_bot=dur_bot, pitch_bot=pitch_bot)

    sample_rate = 16000
    print("TTS audio output:")
    for word in ("hello", "bot"):
        seq = compose_tts(word, char_bot, dur_bot, pitch_bot)
        audio = sequence_to_audio(seq, sample_rate=sample_rate)
        wav_path = save_wav(audio, f"minibots/{word}.wav", sample_rate=sample_rate)
        duration_sec = len(audio) / float(sample_rate)
        print(
            f"  Saved {wav_path} | length={duration_sec:.3f}s "
            f"({len(audio)} samples @ {sample_rate} Hz)"
        )

    print("TTS voice specialists (vowel_formant 2->4->2, consonant_noise 2->4->1):")
    voice_paths = [Path(f"minibots/{n}.npy") for n in ("vowel_formant", "consonant_noise")]
    if all(p.exists() for p in voice_paths):
        print("  Reusing existing saved vowel_formant and consonant_noise specialists.")
    else:
        voice_results = train_voice_specialists(steps=150, population_size=20, seed=args.seed + 95)
        for bot_name in ("vowel_formant", "consonant_noise"):
            bot_weights, metric, soft_score = voice_results[bot_name]
            print(
                f"  Trained '{bot_name:<15}' (params={count_parameters(bot_weights)}): "
                f"metric={metric:.4f} | soft={soft_score:.6f} -> minibots/{bot_name}.npy"
            )

    formant_bot = load_bot("vowel_formant")
    noise_bot = load_bot("consonant_noise")
    print("TTS voice-like audio output (glottal + 8 harmonics + biquad formants):")
    for word in ("hello", "bot", "swarm"):
        seq = compose_tts(word, char_bot, dur_bot, pitch_bot)
        voice_audio = sequence_to_audio(
            seq,
            sample_rate=sample_rate,
            formant_bot=formant_bot,
            noise_bot=noise_bot,
            seed=args.seed,
        )
        wav_path = save_wav(voice_audio, f"minibots/{word}_voice.wav", sample_rate=sample_rate)
        duration_sec = len(voice_audio) / float(sample_rate)
        print(
            f"  Saved {wav_path} | length={duration_sec:.3f}s "
            f"({len(voice_audio)} samples @ {sample_rate} Hz) | exists={wav_path.exists()}"
        )

    print(f"TTS fragment-based rendering ({len(FRAGMENT_LIBRARY)} fragments loaded):")
    for word in ("hello", "bot", "swarm"):
        frag_audio = render_with_fragments(
            word,
            char_bot=char_bot,
            dur_bot=dur_bot,
            pitch_bot=pitch_bot,
            sample_rate=sample_rate,
        )
        wav_path = save_wav(frag_audio, f"minibots/{word}_frag.wav", sample_rate=sample_rate)
        duration_sec = len(frag_audio) / float(sample_rate)
        print(
            f"  Saved {wav_path} | length={duration_sec:.3f}s "
            f"({len(frag_audio)} samples @ {sample_rate} Hz) | exists={wav_path.exists()}"
        )

    print("\nDirect weight-writing validation (duration, 2->4->1):")
    direct_weights, direct_acc, direct_history = run_direct_duration_validation(
        max_attempts=5,
        target_accuracy=0.90,
        weights_path="minibots/duration_direct.npy",
    )
    print(
        f"  Final saved accuracy (direct-written, params={count_parameters(direct_weights)}, "
        f"attempts={len(direct_history)}): {direct_acc:.4f} -> minibots/duration_direct.npy"
    )

    compare_duration_bots(
        direct_path="minibots/duration_direct.npy",
        trained_path="minibots/duration.npy",
        report_path="minibots/duration_direct_validation.json",
        char_bot=char_bot,
        pitch_bot=pitch_bot,
    )

    print("\nRefreshed minibot registry (after TTS swarm):")
    for entry in list_bots():
        print(
            f"  - {entry['name']:<16} | task={entry['task']:<16} | "
            f"acc={entry['accuracy']} | weights={entry['weights_path']}"
        )

    run_merge_demo(seed_a=args.seed + 1, seed_b=args.seed + 2)


if __name__ == "__main__":
    main()
