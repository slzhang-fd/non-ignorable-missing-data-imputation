"""Small IO helpers for simulation scripts."""
from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Any, Dict

import torch


def get_rep(default: int | None = None) -> int:
    value = os.getenv("SLURM_ARRAY_TASK_ID")
    if value is None:
        if default is None:
            raise RuntimeError("SLURM_ARRAY_TASK_ID is not set and no default was supplied.")
        return int(default)
    return int(value)


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_pickle(obj: Any, path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load_pickle(path: str | Path) -> Any:
    with open(path, "rb") as f:
        return pickle.load(f)


def torch_to_cpu_dict(d: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    for k, v in d.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.detach().cpu()
        else:
            out[k] = v
    return out
