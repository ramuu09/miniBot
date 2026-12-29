"""Registry for discovering and loading saved minibots from minibots/."""

from __future__ import annotations

import json
from pathlib import Path

from model import WeightDict
from weight_writer import load_minibot_weights

DEFAULT_MINIBOTS_DIR = Path("minibots")


def list_bots(directory: str | Path = DEFAULT_MINIBOTS_DIR) -> list[dict[str, object]]:
    """Scan directory for bot .json metadata files and return task, accuracy, and weight path."""
    bots_dir = Path(directory)
    if not bots_dir.exists():
        return []

    bots: list[dict[str, object]] = []
    for meta_path in sorted(bots_dir.glob("*.json")):
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue

        # Skip non-bot metadata files such as composed.json.
        if not isinstance(data, dict) or "task" not in data:
            continue

        weights_path = meta_path.with_suffix(".npy")
        bots.append(
            {
                "name": meta_path.stem,
                "task": data["task"],
                "accuracy": data.get("accuracy"),
                "weights_path": str(weights_path),
                "metadata_path": str(meta_path),
            }
        )
    return bots


def load_bot(name: str, directory: str | Path = DEFAULT_MINIBOTS_DIR) -> WeightDict:
    """Load saved minibot weights by registry stem name or task name."""
    bots = list_bots(directory)
    for entry in bots:
        if entry["name"] == name or entry["task"] == name:
            weights_path = Path(str(entry["weights_path"]))
            if not weights_path.exists():
                raise FileNotFoundError(
                    f"Weights file not found for bot '{name}': {weights_path}"
                )
            return load_minibot_weights(weights_path)
    raise KeyError(f"Minibot '{name}' not found in {directory}.")
