"""Canonical dataset paths in the shopping_data project."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
TASKS_DIR = DATA_DIR / "tasks"
RAW_TRAJECTORIES = DATA_DIR / "trajectories" / "raw.jsonl"
SFT_TRAIN_DATA = DATA_DIR / "sft" / "train.jsonl"
