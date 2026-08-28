# -*- coding: utf-8 -*-
"""
Logging helper: write to console and to a timestamped file at the same time.

Usage:
    from src.utils.logger import get_logger
    logger = get_logger("train_3d")
    logger.info("processing ...")
"""
import os
import logging
from datetime import datetime


def get_logger(name, log_dir=None):
    if log_dir is None:
        here = os.path.dirname(os.path.abspath(__file__))
        log_dir = os.path.abspath(os.path.join(here, "..", "..", "results", "logs"))
    os.makedirs(log_dir, exist_ok=True)

    logger = logging.getLogger(name)
    if logger.handlers:          # avoid adding duplicate handlers
        return logger
    logger.setLevel(logging.INFO)

    fmt = logging.Formatter(
        "[%(asctime)s] %(levelname)s %(message)s", datefmt="%H:%M:%S"
    )

    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    fh = logging.FileHandler(os.path.join(log_dir, f"{name}_{stamp}.log"), encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger
