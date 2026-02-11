from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch


def get_project_root() -> Path:
    """
    Resolve repo root regardless of current working directory.
    Looks for pyproject.toml walking up from CWD.
    """
    cwd = Path.cwd().resolve()
    for p in [cwd, *cwd.parents]:
        if (p / "pyproject.toml").exists():
            return p
    # Fallback: assume notebooks/ -> parent
    if cwd.name == "notebooks":
        return cwd.parent
    return cwd


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
