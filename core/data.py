"""Совместимая с базовым экспериментом обработка MSD Task03 Liver."""
from __future__ import annotations
import csv
import gc
import json
import random
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler
from .config import NORMALIZE_MEAN, NORMALIZE_STD

@dataclass(frozen=True)
class SliceRecord:
    patient_id: str
    z: int
    category: int


def iter_index_rows(index_dir):
    index_dir = Path(index_dir)
    csv_file = index_dir / "slices_checkpoint.csv"
    xlsx_file = index_dir / "slices_index.xlsx"
    needed = {"patient_id", "slice_z", "liver_total_px", "tumor_px"}
    if csv_file.is_file():
        with csv_file.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if not needed <= set(reader.fieldnames or []):
                raise ValueError(f"Некорректный индекс {csv_file}: не хватает {needed-set(reader.fieldnames or [])}")
            yield from reader
    elif xlsx_file.is_file():
        from openpyxl import load_workbook
        wb = load_workbook(xlsx_file, read_only=True, data_only=True)
        try:
            ws = wb["Срезы"] if "Срезы" in wb.sheetnames else wb.active
            rows = ws.iter_rows(values_only=True)
            heads = [str(v) for v in next(rows)]
            if not needed <= set(heads):
                raise ValueError(f"Некорректные столбцы в {xlsx_file}")
            for r in rows:
                if r and r[0] is not None:
                    yield dict(zip(heads, r))
        finally:
            wb.close()
    else:
        raise FileNotFoundError(f"Нет slices_checkpoint.csv или slices_index.xlsx в {index_dir}")


def read_index(index_dir, selected_ids):
    selected_ids = set(selected_ids)
    out = defaultdict(list)
    seen = set()
    for r in iter_index_rows(index_dir):
        pid = str(r["patient_id"]).strip()
        if pid not in selected_ids:
            continue
        z = int(r["slice_z"])
        liver = int(r["liver_total_px"] or 0)
        tumor = int(r["tumor_px"] or 0)
        if z < 0 or not 0 <= tumor <= liver:
            raise ValueError(f"Некорректная запись индекса {pid}, z={z}")
        if (pid, z) in seen:
            raise ValueError(f"Повтор среза: {pid}, z={z}")
        seen.add((pid, z))
        out[pid].append(SliceRecord(pid, z, 2 if tumor else 1 if liver else 0))
    if set(out) != selected_ids:
        raise ValueError(f"В индексе отсутствуют пациенты: {sorted(selected_ids-set(out))}")
    for recs in out.values():
        recs.sort(key=lambda r: r.z)
    return out


def read_ms_paths(data_dir):
    data_dir = Path(data_dir)
    info = json.loads((data_dir / "dataset.json").read_text(encoding="utf-8"))
    result = {}
    for entry in info["training"]:
        image = data_dir / entry["image"].removeprefix("./")
        mask = data_dir / entry["label"].removeprefix("./")
        pid = image.name.removesuffix(".nii.gz").removesuffix(".nii")
        if pid in result or not image.is_file() or not mask.is_file():
            raise FileNotFoundError(f"Отсутствует КТ/маска или дубликат: {pid}")
        result[pid] = (image, mask)
    return result


def load_one_volume(pid, paths, records, image_size, hu_window):
    ct_path, mask_path = paths[pid]
    ct = nib.load(str(ct_path))
    seg = nib.load(str(mask_path))
    if ct.ndim != 3 or ct.shape != seg.shape or not np.allclose(ct.affine, seg.affine, atol=1e-3):
        raise ValueError(f"Несовпадение КТ и маски: {pid}")
    w, h, depth = ct.shape
    if (w, h) != (image_size, image_size):
        raise ValueError(f"Размер {pid} = {w}x{h}, а ожидается {image_size}x{image_size}; нет молчаливого resize")
    if [r.z for r in records] != list(range(depth)):
        raise ValueError(f"Индекс Z не согласован с КТ: {pid}")
    low, high = hu_window
    raw = np.asarray(ct.dataobj, dtype=np.float32)
    np.clip(raw, low, high, out=raw)
    raw -= low
    raw /= high - low
    image = np.ascontiguousarray(raw.transpose(2, 1, 0), dtype=np.float16)
    del raw
    mask_raw = np.asarray(seg.dataobj, dtype=np.uint8)
    if not np.isin(np.unique(mask_raw), (0, 1, 2)).all():
        raise ValueError(f"Неожиданные значения классов у {pid}")
    mask = np.ascontiguousarray(mask_raw.transpose(2, 1, 0))
    for rec in records:
        m = mask[rec.z]
        cat = 2 if (m == 2).any() else 1 if (m == 1).any() else 0
        if rec.category != cat:
            raise ValueError(f"Индекс устарел: {pid}, z={rec.z}")
    return image, mask


class RamVolumes:
    def __init__(self):
        self.images = {}
        self.masks = {}
        self.bytes_total = 0

    def load(self, ids, paths, index, image_size, hu_window, logger=None, name="Data"):
        begin = time.monotonic()
        for n, pid in enumerate(ids, 1):
            image, mask = load_one_volume(pid, paths, index[pid], image_size, hu_window)
            self.images[pid], self.masks[pid] = image, mask
            self.bytes_total += image.nbytes + mask.nbytes
            if logger:
                logger.info("[%s %d/%d] %s: %d slices; RAM %.2f GiB", name, n, len(ids), pid,
                            len(mask), self.bytes_total / 2**30)
        gc.collect()
        if logger:
            logger.info("Загружено %s: %.1f минут", name, (time.monotonic()-begin)/60)


def prepare_input(volume: np.ndarray, z: int, context_slices=3):
    last = len(volume) - 1
    if context_slices == 3:
        indices = (max(0, z-1), z, min(last, z+1))
    elif context_slices == 1:
        indices = (z, z, z)
    else:
        raise ValueError("context_slices допускает 1 или 3; вход timm всегда 3-канальный")
    x = torch.from_numpy(np.stack([volume[i] for i in indices], 0).astype(np.float32))
    return x


def normalize_input(x):
    mean = x.new_tensor(NORMALIZE_MEAN).view(3, 1, 1)
    std = x.new_tensor(NORMALIZE_STD).view(3, 1, 1)
    return (x - mean) / std


class SliceDataset(Dataset):
    def __init__(self, ids, index, ram, augment=False, context_slices=3):
        self.records = [r for pid in ids for r in index[pid]]
        self.ram = ram
        self.augment = augment
        self.context_slices = context_slices

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        x = prepare_input(self.ram.images[rec.patient_id], rec.z, self.context_slices)
        y = torch.from_numpy(self.ram.masks[rec.patient_id][rec.z].astype(np.int64))
        if self.augment:
            if random.random() < 0.5:
                x, y = x.flip(-1), y.flip(-1)
            if random.random() < 0.5:
                k = random.choice((1, 2, 3))
                x, y = torch.rot90(x, k, (-2, -1)), torch.rot90(y, k, (-2, -1))
            if random.random() < 0.5:
                x = (x * random.uniform(.90, 1.10) + random.uniform(-.04, .04)).clamp(0, 1)
        return normalize_input(x), y, rec.patient_id


class PatientBalancedSampler(Sampler):
    """Категория -> пациент -> срез, с возвращением, как в базовом коде."""
    def __init__(self, dataset, proportions, samples_per_epoch, seed):
        self.groups = {k: defaultdict(list) for k in (0, 1, 2)}
        for i, r in enumerate(dataset.records):
            self.groups[r.category][r.patient_id].append(i)
        if any(not self.groups[k] for k in range(3)):
            raise ValueError("В Train отсутствует категория срезов")
        self.proportions = tuple(proportions)
        self.samples_per_epoch = samples_per_epoch
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.samples_per_epoch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch * 1009)
        patients = [list(self.groups[cat]) for cat in range(3)]
        for _ in range(self.samples_per_epoch):
            cat = rng.choices((0, 1, 2), weights=self.proportions, k=1)[0]
            pid = rng.choice(patients[cat])
            yield rng.choice(self.groups[cat][pid])
