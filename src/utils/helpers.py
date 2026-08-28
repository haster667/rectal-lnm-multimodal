# -*- coding: utf-8 -*-
"""
Shared utilities: config loading / random seed / device selection / checkpoints.

Used by every training and prediction script in this repository to keep
experiments reproducible (this module is the basis of the reproducibility
statement in the accompanying manuscript).
"""
import os
import random
import yaml
import numpy as np


def load_config(name):
    """Load a YAML file from the repository ``configs/`` directory by stem name
    (e.g. ``load_config("preprocessing")`` reads ``configs/preprocessing.yaml``)."""
    here = os.path.dirname(os.path.abspath(__file__))          # src/utils
    cfg_dir = os.path.join(here, "..", "..", "configs")
    path = os.path.abspath(os.path.join(cfg_dir, f"{name}.yaml"))
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def project_path(*parts):
    """Absolute path anchored at the repository root (the parent of ``src/``)."""
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(here, "..", "..", *parts))


def set_seed(seed=42):
    """Seed every random source; must be called before any experiment run."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # trade a little speed for reproducibility
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def get_device():
    """Return cuda when available, else cpu, and print device information."""
    import torch
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"[device] GPU: {p.name} | VRAM {p.total_memory/1e9:.1f} GB")
        return torch.device("cuda")
    print("[device] WARNING: running on CPU (training will be very slow)")
    return torch.device("cpu")


def save_checkpoint(state, path):
    import torch
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)


def load_checkpoint(path, map_location="cpu"):
    import torch
    return torch.load(path, map_location=map_location)
