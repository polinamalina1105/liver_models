from __future__ import annotations
import logging
import random
import sys
from pathlib import Path
import numpy as np
import torch


def logger_for(run_dir):
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    log = logging.getLogger("liver_train")
    log.setLevel(logging.INFO)
    log.propagate = False
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(run_dir/"train.log", encoding="utf-8")):
        handler.setFormatter(fmt)
        log.addHandler(handler)
    return log


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def gpu_memory():
    if not torch.cuda.is_available():
        return "CUDA нет"
    return (f"allocated={torch.cuda.memory_allocated()/2**30:.2f} GiB; "
            f"peak={torch.cuda.max_memory_allocated()/2**30:.2f} GiB")


def atomic_save(data, destination):
    destination = Path(destination)
    tmp = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(data,tmp)
    tmp.replace(destination)
