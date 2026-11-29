import json
import os
import re
import subprocess
import time
from datetime import datetime


def sanitize_name(name):
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name).strip())
    return cleaned.strip("_") or "default"


def get_git_metadata():
    branch = None
    commit = None
    is_dirty = None

    try:
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        status_out = subprocess.check_output(
            ["git", "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        is_dirty = bool(status_out)
    except Exception:
        pass

    return branch, commit, is_dirty


def get_curriculum_phase(episode, max_episodes):
    progress = episode / max(1, max_episodes)
    if progress <= 0.2:
        return 1
    if progress <= 0.6:
        return 2
    return 3


class RunLogger:
    """Lightweight JSON logger for training runs (logs/train) and evaluations (logs/eval)."""

    def __init__(self, category, run_type, label, config, base_dir="logs"):
        if category not in ("train", "eval"):
            raise ValueError(f"Unsupported log category '{category}'. Use 'train' or 'eval'.")

        self.category = category
        self.run_type = sanitize_name(run_type)
        self.label = sanitize_name(label)
        self.base_dir = base_dir
        self.start_time = time.time()
        self.started_at = datetime.now()

        file_ts = self.started_at.strftime("%Y-%m-%d_%H-%M-%S")
        self.output_dir = os.path.join(self.base_dir, self.category)
        self.filepath = os.path.join(
            self.output_dir,
            f"{self.run_type}_{self.label}_{file_ts}.json",
        )

        git_branch, git_commit, git_dirty = get_git_metadata()

        self.data = {
            "category": self.category,
            "run_type": self.run_type,
            "label": self.label,
            "timestamp": self.started_at.isoformat(timespec="seconds"),
            "status": "in_progress",
            "duration_sec": 0.0,
            "git_branch": git_branch,
            "git_commit": git_commit,
            "git_dirty": git_dirty,
            "config": config,
        }

        if self.category == "train":
            self.data["train_history"] = []
            self.data["eval_history"] = []
        else:
            self.data["results"] = []

    def log_train(self, **metrics):
        self.data["train_history"].append(metrics)

    def log_eval(self, **metrics):
        self.data["eval_history"].append(metrics)

    def add_result(self, result):
        self.data["results"].append(result)

    def save(self, status="in_progress"):
        os.makedirs(self.output_dir, exist_ok=True)
        self.data["status"] = status
        self.data["duration_sec"] = round(time.time() - self.start_time, 2)

        with open(self.filepath, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2)

        return self.filepath
