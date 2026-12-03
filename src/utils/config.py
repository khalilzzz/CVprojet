# Cours : hors cours (reproductibilité) : lecture des configs YAML et graines aléatoires
"""we made this file so that every script reads its settings the same way. all the numbers of the
project, like thresholds, frame gaps, the crop or the fps, live in the yaml files of configs/ and
not in the code, so a run can be done again exactly. we also fix the random seeds here, because
RANSAC and the bootstrap draw random samples and we want the same results every time"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]       # the project folder, whatever the current folder is


# reads a yaml config and returns it as a dict, a relative path is taken from the project folder
def load_config(path: str | Path) -> dict:
    path = Path(path)
    if not path.is_absolute():
        path = REPO_ROOT / path                        # so "configs/demo.yaml" works from anywhere
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


# fixes the seeds of python and numpy and returns a numpy random generator built from the same seed
def set_seed(seed: int) -> np.random.Generator:
    random.seed(seed)
    np.random.seed(seed)
    return np.random.default_rng(seed)
