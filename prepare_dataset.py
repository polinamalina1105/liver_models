# -*- coding: utf-8 -*-
"""Готовит индекс Task03 Liver и фиксированные 3 фолда при прежнем TEST.

python prepare_dataset.py --mode all
python prepare_dataset.py --mode folds       # готовый индекс уже существует
python prepare_dataset.py --mode index       # только индекс

Никогда не перезаписывает split.json. Перегенерация folds3.json требует явного --force-folds.
"""
from __future__ import annotations
import argparse
import csv
import json
import os
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np
from core.config import digest_json, file_sha256, read_json, validate_folds, write_json
from core.data import iter_index_rows, read_ms_paths

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("LIVER_DATA_DIR", PROJECT_DIR / "data" / "Task03_Liver"))
INDEX_DIR = Path(os.environ.get("LIVER_INDEX_DIR", PROJECT_DIR / "dataset_index"))

HEADERS = [
    "patient_id", "slice_z", "category", "image_path", "mask_path", "width_px", "height_px",
    "spacing_x_mm", "spacing_y_mm", "spacing_z_mm", "liver_total_px", "liver_tissue_px",
    "tumor_px", "liver_fraction", "tumor_fraction", "tumor_in_liver_fraction",
    "liver_xmin", "liver_ymin", "liver_xmax", "liver_ymax",
    "tumor_xmin", "tumor_ymin", "tumor_xmax", "tumor_ymax",
]


def bounding_box(mask):
    yy, xx = np.nonzero(mask)
    if not len(xx):
        return ("", "", "", "")
    return (int(xx.min()), int(yy.min()), int(xx.max()), int(yy.max()))


def generate_index(data_dir, index_dir, force=False, export_xlsx=False):
    index_dir.mkdir(parents=True, exist_ok=True)
    csv_file = index_dir / "slices_checkpoint.csv"
    if csv_file.exists() and not force:
        print(f"Индекс существует: {csv_file} (перезапись только с --force-index)")
        return
    paths = read_ms_paths(data_dir)
    temp_file = csv_file.with_suffix(".csv.tmp")
    rows_written = 0
    try:
        with temp_file.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.writer(stream)
            writer.writerow(HEADERS)
            for n, pid in enumerate(sorted(paths, key=lambda x: int(x.rsplit("_", 1)[-1])), 1):
                image_path, mask_path = paths[pid]
                ct, seg = nib.load(str(image_path)), nib.load(str(mask_path))
                if ct.ndim != 3 or ct.shape != seg.shape or not np.allclose(ct.affine, seg.affine, atol=1e-3):
                    raise ValueError(f"Несовпадение КТ/маски: {pid}")
                mask = np.asarray(seg.dataobj, dtype=np.uint8)
                if not np.isin(np.unique(mask), [0,1,2]).all():
                    raise ValueError(f"Неправильные классы разметки: {pid}")
                w,h,nz = mask.shape
                sx,sy,sz = (float(v) for v in ct.header.get_zooms()[:3])
                for z in range(nz):
                    m = mask[:,:,z]
                    tumor = m == 2
                    liver = m != 0
                    t = int(tumor.sum())
                    l = int(liver.sum())
                    category = "Печень с опухолью" if t else "Печень без опухоли" if l else "Без печени"
                    writer.writerow((pid,z,category,str(image_path),str(mask_path),w,h,sx,sy,sz,
                                     l,l-t,t,round(l/(w*h),8),round(t/(w*h),8),
                                     round(t/l,8) if l else 0.,*bounding_box(liver),*bounding_box(tumor)))
                    rows_written += 1
                print(f"[{n}/{len(paths)}] {pid}: {nz} slices; всего {rows_written}", flush=True)
        temp_file.replace(csv_file)
    finally:
        if temp_file.exists():
            temp_file.unlink()
    print(f"Индекс: {csv_file}; строк: {rows_written}")
    if export_xlsx:
        export_excel(csv_file, index_dir / "slices_index.xlsx")


def export_excel(csv_file, output):
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill
    wb = Workbook(write_only=False)
    ws = wb.active
    ws.title = "Срезы"
    with csv_file.open(encoding="utf-8-sig", newline="") as stream:
        for i, row in enumerate(csv.reader(stream)):
            if i:
                for j in range(len(row)):
                    if j not in (0,2,3,4) and row[j]:
                        row[j] = float(row[j]) if j in (7,8,9,13,14,15) else int(row[j])
            ws.append(row)
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    for cell in ws[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="15324E")
    wb.save(output)
    print(f"Excel: {output}")


def percentile(sorted_values, p):
    # линейная интерполяция как в исходном create_split.py
    x = (len(sorted_values)-1) * p
    lo, hi = int(x), min(int(x)+1,len(sorted_values)-1)
    return sorted_values[lo]*(hi-x)+sorted_values[hi]*(x-lo)


def make_folds(index_dir, force=False, seed=42):
    split_path = index_dir / "split.json"
    fold_path = index_dir / "folds3.json"
    if fold_path.exists() and not force:
        validate_folds(fold_path)
        print(f"Фолды уже существуют: {fold_path}. Без изменений.")
        return
    original = read_json(split_path)
    for section, target in (("train",91),("val",20),("test",20)):
        if len(original.get(section, [])) != target:
            raise ValueError(f"В старом split.json ожидается {section}={target}")
    cv_ids = set(original["train"]) | set(original["val"])
    test_ids = set(original["test"])
    if len(cv_ids) != 111 or len(test_ids) != 20 or cv_ids & test_ids:
        raise ValueError("Старый split.json некорректен")
    areas = defaultdict(int)
    counts = defaultdict(int)
    for row in iter_index_rows(index_dir):
        pid = str(row["patient_id"]).strip()
        areas[pid] += int(row["tumor_px"] or 0)
        counts[pid] += 1
    if set(counts) != cv_ids | test_ids:
        raise ValueError(f"Пациенты индекса не совпадают со split.json: отсутствуют {cv_ids|test_ids-set(counts)}")
    positive = sorted(areas[p] for p in cv_ids if areas[p] > 0)
    if not positive:
        raise ValueError("Не найдена опухолевая разметка")
    q25, q75 = percentile(positive,.25), percentile(positive,.75)
    groups = defaultdict(list)
    for pid in cv_ids:
        area = areas[pid]
        category = "none" if area == 0 else "small" if area <= q25 else "medium" if area <= q75 else "large"
        groups[category].append(pid)
    rng = random.Random(seed)
    folds = [[],[],[]]
    # сквозной round-robin обеспечивает точно 37 исследований при сумме 111
    cursor = 0
    for category in ("none","small","medium","large"):
        members = sorted(groups[category])
        rng.shuffle(members)
        for pid in members:
            folds[cursor % 3].append(pid)
            cursor += 1
    folds = [sorted(f) for f in folds]
    payload = {
        "seed": seed,
        "source_split_sha256": file_sha256(split_path),
        "stratification": "CV train+val only: patient tumor pixel sum; 0 / <=p25 / p25..p75 / >p75",
        "tumor_pixel_quartiles": {"p25":q25,"p75":q75},
        "folds": folds,
        "test": sorted(test_ids),
    }
    if any(len(f)!=37 for f in folds):
        raise AssertionError([len(f) for f in folds])
    if set().union(*map(set, folds)) != cv_ids:
        raise AssertionError("Потеря или дублирование пациента")
    write_json(fold_path, payload)
    validate_folds(fold_path)
    for k,fold in enumerate(folds,1):
        print(f"Fold {k}: {len(fold)}; распределение=" +
              str(dict(Counter("none" if areas[p]==0 else "small" if areas[p]<=q25 else
                               "medium" if areas[p]<=q75 else "large" for p in fold))))
    print(f"Test: {len(test_ids)} пациентов, неизменённый. {fold_path}")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("all","index","folds"), default="folds")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--index-dir", type=Path, default=INDEX_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force-index", action="store_true")
    parser.add_argument("--force-folds", action="store_true")
    parser.add_argument("--export-xlsx", action="store_true")
    args=parser.parse_args()
    if args.mode in ("index","all"):
        generate_index(args.data_dir,args.index_dir, args.force_index,args.export_xlsx)
    if args.mode in ("folds","all"):
        make_folds(args.index_dir,args.force_folds,args.seed)

if __name__ == "__main__":
    main()
