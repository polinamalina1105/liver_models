
# -*- coding: utf-8 -*-
"""Калибровка порога каждой модели на собственном Val-фолде.

Разместите этот файл в КОРНЕ проекта (рядом с run_experiment.py и папкой core).
Запуск: python calibrate_ensemble.py

По умолчанию веса берутся из исторической папки ensemble/. В полном pipeline
LIVER_MODEL_DIR указывает на experiments/<experiment_id>/unetpp/.

Результаты:
 <model_dir>/<encoder>/fold_<k>/thresholds.csv       - метрики по порогам
 <model_dir>/<encoder>/fold_<k>/best_threshold.json  - выбранный порог
 <model_dir>/ensemble_thresholds.csv                 - средние пороги ансамблей
 <model_dir>/<ensemble_name>.json                    - состав ансамбля

Тестовые исследования никогда не загружаются. Лучший порог определяется только
по tumor_macro_dice (усреднение Dice по исследованиям с GT опухоли).
"""
from __future__ import annotations

import csv
import gc
import json
import os
from datetime import datetime
from decimal import Decimal
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from core.config import (
    ENCODERS, file_sha256, fold_lists, read_json, write_json,
)
from core.data import RamVolumes, SliceDataset, read_index, read_ms_paths
from core.metrics import confusion_metrics
from core.models import create_model

# ============================================================================
# НАСТРОЙКИ. Меняем здесь, обучение менять не требуется.
# ============================================================================
PROJECT_DIR = Path(__file__).resolve().parent
INDEX_DIR = Path(os.environ.get("LIVER_INDEX_DIR", PROJECT_DIR / "dataset_index"))
FOLDS_FILE = INDEX_DIR / "folds3.json"
OUTPUT_DIR = Path(os.environ.get("LIVER_MODEL_DIR", PROJECT_DIR / "ensemble"))
ARCHITECTURE = "unetpp"

# Режимы: "calibrate" (только Val и CSV), "ensemble" (только усреднение CSV),
#         "both" (оба действия подряд).
MODE = os.environ.get("LIVER_CALIBRATION_MODE", "calibrate")

# Модели, для которых калибруем конкретные фолды.
SELECTED_ENCODERS = [
    value.strip() for value in os.environ.get(
        "LIVER_ENCODERS", "resnet50,densenet201,efficientnet_b4,convnextv2_nano"
    ).split(",") if value.strip()
]
SELECTED_FOLDS = [
    int(value.strip()) for value in os.environ.get("LIVER_FOLDS", "1,2,3").split(",")
    if value.strip()
]
MODELS_AND_FOLDS = {encoder: SELECTED_FOLDS for encoder in SELECTED_ENCODERS}

# Данные КТ и масок берутся по data_dir из сохранённой конфигурации
# каждого checkpoint. Если датасет перенесли, задайте LIVER_DATA_DIR.
DATA_DIR_OVERRIDE = (
    Path(os.environ["LIVER_DATA_DIR"]) if os.environ.get("LIVER_DATA_DIR") else None
)

# Диапазон ВКЛЮЧАЯ обе границы. 0.10, 0.15, ..., 0.90 = 17 значений.
THRESHOLD_MIN = 0.10
THRESHOLD_MAX = 0.90
THRESHOLD_STEP = 0.05

VAL_BATCH_SIZE = int(os.environ.get("LIVER_VAL_BATCH_SIZE", "4"))
LOG_EVERY_BATCHES = 250
DEVICE = os.environ.get("LIVER_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")

# Определения ансамблей. None означает ВСЕ пары из MODELS_AND_FOLDS.
# Можно построить несколько разных ансамблей из ранее откалиброванных моделей.
ENSEMBLES = {
    "all_selected": None,
    # "efficientnet_b4_3fold": [("efficientnet_b4", 1),
    #                            ("efficientnet_b4", 2), ("efficientnet_b4", 3)],
}
# ============================================================================

CSV_COLUMNS = [
    "threshold", "is_best", "n_val_patients", "n_tumor_patients",
    "liver_macro_precision", "liver_macro_recall", "liver_macro_dice",
    "tumor_macro_precision", "tumor_macro_recall", "tumor_macro_dice",
    "liver_micro_dice", "tumor_micro_dice", "fp_no_tumor_slices_pct",
    "fp_patients_without_tumor",
]


def grid() -> list[float]:
    start, end, step = map(lambda v: Decimal(str(v)),
                           (THRESHOLD_MIN, THRESHOLD_MAX, THRESHOLD_STEP))
    if step <= 0 or start <= 0 or end >= 1 or start > end:
        raise ValueError("Нужны 0 < MIN <= MAX < 1 и положительный STEP")
    size = (end - start) / step
    if size != size.to_integral_value():
        raise ValueError("(THRESHOLD_MAX-THRESHOLD_MIN) должен делиться на STEP")
    return [float(start + step * i) for i in range(int(size) + 1)]


def selected_members() -> list[tuple[str, int]]:
    result = []
    for encoder, folds in MODELS_AND_FOLDS.items():
        if not folds or len(set(folds)) != len(folds):
            raise ValueError(f"Пустые/повторные фолды: {encoder}: {folds}")
        for fold in folds:
            if fold not in (1, 2, 3):
                raise ValueError(f"Неверный fold={fold} у {encoder}")
            result.append((encoder, fold))
    if not result:
        raise ValueError("MODELS_AND_FOLDS пуст")
    return result


def output_model_dir(encoder: str, fold: int) -> Path:
    """Ищем уже существующий каталог: fold_1 или fold1. Ничего не копируем."""
    conventional = OUTPUT_DIR / encoder / f"fold_{fold}"
    compact = OUTPUT_DIR / encoder / f"fold{fold}"
    candidates = [p for p in (conventional, compact) if p.is_dir()]
    if len(candidates) > 1:
        raise ValueError(
            f"Для {encoder}, fold={fold} найдены две папки: {conventional} и {compact}. "
            "Оставьте только один вариант во избежание путаницы."
        )
    if not candidates:
        raise FileNotFoundError(
            f"Нет папки с моделью: {conventional} (или {compact}). "
            "Модели должны быть заранее размещены в ensemble/."
        )
    return candidates[0]


def checkpoint_and_config(encoder: str, fold: int):
    """Читаем ВСЁ необходимое из ensemble/, не обращаясь к experiments/."""
    source = output_model_dir(encoder, fold) / "best_model.pth"
    if not source.is_file():
        raise FileNotFoundError(f"Нет обученной модели: {source}")
    if encoder not in ENCODERS:
        raise ValueError(f"{encoder} отсутствует в core/config.py -> ENCODERS. "
                         "Проверьте актуальность core/ вашего проекта.")
    # Только веса и простые поля конфигурации; не исполняем произвольный pickle.
    ckpt = torch.load(source, map_location="cpu", weights_only=False)
    for key, expected in (("encoder", encoder), ("fold", fold),
                          ("architecture", ARCHITECTURE)):
        if ckpt.get(key) != expected:
            raise ValueError(f"{source}: {key}={ckpt.get(key)!r}, ожидалось {expected!r}")
    if ckpt.get("encoder_timm_name") != ENCODERS[encoder]:
        raise ValueError(f"{source}: версия timm-энкодера отличается от core.config")
    if ckpt.get("fold_sha256") != file_sha256(FOLDS_FILE):
        raise ValueError(f"{source}: folds3.json изменился после обучения")
    _, val_ids, test_ids, split_hash = fold_lists(FOLDS_FILE, fold)
    if ckpt.get("split_hash") != split_hash:
        raise ValueError(f"{source}: train/val/test разделение не совпадает")
    if set(val_ids) & set(test_ids):
        raise RuntimeError("В Val обнаружены тестовые ID")
    config = ckpt.get("config")
    if not isinstance(config, dict):
        # Совместимость с моделью, где config.json лежит рядом с весами.
        local_config = source.parent / "config.json"
        if not local_config.is_file():
            raise ValueError(f"{source}: нет config в checkpoint и {local_config}")
        config = read_json(local_config)
    config = dict(config)
    if DATA_DIR_OVERRIDE is not None:
        config["data_dir"] = str(DATA_DIR_OVERRIDE)
    config["index_dir"] = str(INDEX_DIR)
    for key in ("data_dir", "index_dir", "image_size", "hu_window", "context_slices"):
        if key not in config:
            raise ValueError(f"{source}: в config отсутствует {key}")
    if int(config["context_slices"]) not in (1, 3):
        raise ValueError("Ожидался 1 или 3 входных среза")
    if not Path(config["data_dir"]).is_dir():
        raise FileNotFoundError(
            f"Датасет отсутствует: {config['data_dir']} (в checkpoint); "
            "задайте DATA_DIR_OVERRIDE в настройках скрипта"
        )
    return source, ckpt, config, val_ids


def make_val_loader(config: dict, val_ids: list[str]):
    paths = read_ms_paths(Path(config["data_dir"]))
    index = read_index(Path(config["index_dir"]), val_ids)
    ram = RamVolumes()
    ram.load(val_ids, paths, index, int(config["image_size"]),
             config["hu_window"], logger=None, name="VAL")
    dataset = SliceDataset(val_ids, index, ram, augment=False,
                           context_slices=int(config["context_slices"]))
    loader = DataLoader(dataset, batch_size=VAL_BATCH_SIZE, shuffle=False,
                        num_workers=0, pin_memory=(DEVICE == "cuda"))
    return loader


@torch.inference_mode()
def evaluate_thresholds(model, loader, val_ids: list[str], thresholds: list[float]):
    """Суммируем TP/FP/FN по 3D-исследованиям; не сохраняем гигантские вероятностные карты.

    Семантика класса: p2 >= t -> 2, иначе argmax(p0,p1) -> 0 или 1.
    Метрики и пустые знаменатели согласованы с core.metrics.MetricsCollector.
    """
    model.eval()
    device = torch.device(DEVICE)
    ts = torch.tensor(thresholds, device=device, dtype=torch.float32)[:, None, None, None]
    count = len(thresholds)
    # Ось 1: [L_TP, L_FP, L_FN, T_TP, T_FP, T_FN, GT_tumor_pixels,
    #          n_no_tumor_slices, fp_no_tumor_slices]
    stats = {pid: np.zeros((count, 9), dtype=np.int64) for pid in val_ids}
    if not stats:
        raise ValueError("Пустой Val")
    for batch_num, (x, y, pids) in enumerate(loader, 1):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        if DEVICE == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(x)
        else:
            logits = model(x)
        p = torch.softmax(logits.float(), dim=1)
        # Вместо полного многоклассового предсказания создаем маски сразу для
        # всех порогов. Порог меняет опухоль; оставшиеся пиксели = фон/печень.
        tumor_pred = p[:, 2].unsqueeze(0) >= ts                    # [T, B, H, W]
        liver_pred = tumor_pred | (p[:, 1] > p[:, 0]).unsqueeze(0)
        tumor_gt = (y == 2).unsqueeze(0)
        liver_gt = (y > 0).unsqueeze(0)
        sum_hw = lambda t: t.sum(dim=(2, 3), dtype=torch.int64)

        ltp = sum_hw(liver_pred & liver_gt)
        lfp = sum_hw(liver_pred & ~liver_gt)
        lfn = sum_hw(~liver_pred & liver_gt)
        ttp = sum_hw(tumor_pred & tumor_gt)
        tfp = sum_hw(tumor_pred & ~tumor_gt)
        tfn = sum_hw(~tumor_pred & tumor_gt)
        # Повторяем числа для каждого порога, чтобы собрать в один массив.
        ngt = tumor_gt.sum(dim=(2, 3), dtype=torch.int64).expand(count, -1)
        no_tumor = (ngt == 0)
        false_tumor_slice = no_tumor & tumor_pred.any(dim=(2, 3))
        values = torch.stack((ltp, lfp, lfn, ttp, tfp, tfn, ngt,
                              no_tumor.long(), false_tumor_slice.long()), dim=2)
        values = values.cpu().numpy()  # [T, B, 9]; одна синхронизация на batch
        for b, pid in enumerate(pids):
            stats[pid] += values[:, b, :]
        if batch_num % LOG_EVERY_BATCHES == 0 or batch_num == len(loader):
            print(f"  VAL: {batch_num}/{len(loader)} батчей", flush=True)
    return [summarize_threshold(stats, i, threshold, val_ids)
            for i, threshold in enumerate(thresholds)]


def summarize_threshold(stats, index, threshold, patient_ids):
    all_liver = np.zeros(3, dtype=np.int64)
    all_tumor = np.zeros(3, dtype=np.int64)
    liver_rows, tumor_rows = [], []
    n_no_tumor_slices, n_fp_slices, fp_empty_patients = 0, 0, 0
    for pid in patient_ids:
        s = stats[pid][index]
        liver = tuple(int(v) for v in s[0:3])
        tumor = tuple(int(v) for v in s[3:6])
        all_liver += liver
        all_tumor += tumor
        liver_rows.append(confusion_metrics(*liver))
        if s[6] > 0:
            tumor_rows.append(confusion_metrics(*tumor))
        elif tumor[1] > 0:
            fp_empty_patients += 1
        n_no_tumor_slices += int(s[7])
        n_fp_slices += int(s[8])

    avg = lambda rows, name: float(np.mean([row[name] for row in rows])) if rows else 0.0
    return {
        "threshold": threshold,
        "is_best": 0,
        "n_val_patients": len(patient_ids),
        "n_tumor_patients": len(tumor_rows),
        "liver_macro_precision": avg(liver_rows, "precision"),
        "liver_macro_recall": avg(liver_rows, "recall"),
        "liver_macro_dice": avg(liver_rows, "dice"),
        "tumor_macro_precision": avg(tumor_rows, "precision"),
        "tumor_macro_recall": avg(tumor_rows, "recall"),
        "tumor_macro_dice": avg(tumor_rows, "dice"),
        "liver_micro_dice": confusion_metrics(*all_liver)["dice"],
        "tumor_micro_dice": confusion_metrics(*all_tumor)["dice"],
        "fp_no_tumor_slices_pct": 100 * n_fp_slices / max(1, n_no_tumor_slices),
        "fp_patients_without_tumor": fp_empty_patients,
    }


def choose_best(rows):
    if not rows or not rows[0]["n_tumor_patients"]:
        raise ValueError("Нет ни одного пациента с опухолью в Val")
    # Только Dice опухоли; при равенстве берем более высокий порог.
    best = max(rows, key=lambda row: (float(row["tumor_macro_dice"]),
                                      float(row["threshold"])))
    for row in rows:
        row["is_best"] = int(row is best)
    return best


def atomic_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    try:
        with temp.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def calibrate_one(encoder, fold, loader, source, ckpt, config, val_ids, thresholds):
    target = output_model_dir(encoder, fold)
    # Веса уже находятся здесь. Не переносим и не переписываем их.
    checksum = file_sha256(source)
    model = create_model(ARCHITECTURE, encoder, pretrained=False)
    try:
        model.load_state_dict(ckpt["model"], strict=True)
        model = model.to(DEVICE)
        print(f"  Загрузка модели: {encoder} fold={fold}, best epoch={ckpt['epoch']}", flush=True)
        rows = evaluate_thresholds(model, loader, val_ids, thresholds)
    finally:
        del model
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
    best = choose_best(rows)
    atomic_csv(target / "thresholds.csv", CSV_COLUMNS, rows)
    write_json(target / "best_threshold.json", {
        "encoder": encoder, "architecture": ARCHITECTURE, "fold": fold,
        "threshold": best["threshold"], "tumor_macro_dice": best["tumor_macro_dice"],
        "liver_macro_dice": best["liver_macro_dice"],
        "source_checkpoint": str(source), "checkpoint_sha256": checksum,
        "epoch": int(ckpt["epoch"]), "fold_sha256": file_sha256(FOLDS_FILE),
        "validation_patient_ids": list(val_ids),
        "threshold_grid": thresholds,
        "prediction_rule": "p2>=threshold => tumor; otherwise p1>p0 => liver, else background",
        "selection_rule": "maximum tumor_macro_dice; tie -> larger threshold",
        "created_at": datetime.now().isoformat(timespec="seconds"),
    })
    print(f"  BEST: t={best['threshold']:.2f}; tumor Dice={best['tumor_macro_dice']:.5f}; "
          f"liver Dice={best['liver_macro_dice']:.5f}", flush=True)
    return best


def run_calibration(members):
    thresholds = grid()
    print(f"Проверяем пороги: {thresholds}", flush=True)
    # Один Val-фолд загружаем один раз и используем для всех его энкодеров
    # при совпадающих параметрах обработки входа.
    # Прежде чем загружать большие тома, проверяем наличие всех 9 весов.
    for enc, fold in members:
        folder = output_model_dir(enc, fold)
        if not (folder / "best_model.pth").is_file():
            raise FileNotFoundError(f"Отсутствуют веса: {folder / 'best_model.pth'}")
    for fold in sorted(set(f for _, f in members)):
        loader, cache_key = None, None
        try:
            for encoder, k in members:
                if k != fold:
                    continue
                print(f"\n{'='*65}\n{encoder} / fold_{fold}", flush=True)
                source, ckpt, cfg, val_ids = checkpoint_and_config(encoder, fold)
                key = (tuple(val_ids), str(cfg["data_dir"]), str(cfg["index_dir"]),
                       int(cfg["image_size"]), tuple(cfg["hu_window"]),
                       int(cfg["context_slices"]))
                if key != cache_key:
                    if loader is not None:
                        del loader
                        gc.collect()
                    print("  Загружаем только Val-данные в оперативную память...", flush=True)
                    loader = make_val_loader(cfg, val_ids)
                    cache_key = key
                    print(f"  Val исследований: {len(val_ids)}; срезов: {len(loader.dataset)}", flush=True)
                calibrate_one(encoder, fold, loader, source, ckpt, cfg, val_ids, thresholds)
                del ckpt
        finally:
            if loader is not None:
                del loader
            gc.collect()
            if DEVICE == "cuda":
                torch.cuda.empty_cache()


def read_best_from_csv(encoder, fold):
    folder = output_model_dir(encoder, fold)
    if not (folder / "best_model.pth").is_file():
        raise FileNotFoundError(f"Нет весов ансамбля: {folder / 'best_model.pth'}")
    csv_path = folder / "thresholds.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Нет CSV калибровки: {csv_path}")
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Пустой CSV: {csv_path}")
    # Используем CSV как первичный источник. Пересчитываем max по Dice,
    # не используем JSON и не используем тестовые метрики.
    try:
        best = max(rows, key=lambda r: (float(r["tumor_macro_dice"]),
                                        float(r["threshold"])))
        t = float(best["threshold"])
    except (KeyError, ValueError) as exc:
        raise ValueError(f"Ошибка формата {csv_path}") from exc
    if not 0 < t < 1:
        raise ValueError(f"Некорректный порог в {csv_path}")
    return t


def run_ensembles(members):
    summaries = []
    for name, specified in ENSEMBLES.items():
        group = members if specified is None else list(specified)
        if not group or len(set(group)) != len(group):
            raise ValueError(f"Пустой или повторяющийся состав ансамбля {name}")
        values = []
        for enc, fold in group:
            value = read_best_from_csv(enc, fold)
            relative = output_model_dir(enc, fold).relative_to(OUTPUT_DIR).as_posix()
            values.append({"encoder": enc, "fold": fold, "threshold": value,
                           "checkpoint": f"{relative}/best_model.pth",
                           "thresholds_csv": f"{relative}/thresholds.csv"})
        mean_threshold = sum(m["threshold"] for m in values) / len(values)
        write_json(OUTPUT_DIR / f"{name}.json", {
            "name": name, "architecture": ARCHITECTURE,
            "members": values, "threshold": mean_threshold,
            "threshold_rule": "arithmetic_mean_of_individual_val_optimal_thresholds",
            "created_at": datetime.now().isoformat(timespec="seconds"),
        })
        summaries.append({"ensemble": name, "n_models": len(values),
                          "threshold": mean_threshold,
                          "members": "; ".join(f"{m['checkpoint'].removesuffix('/best_model.pth')}:{m['threshold']:.2f}"
                                             for m in values)})
        print(f"Ансамбль '{name}': n={len(values)}, средний порог={mean_threshold:.5f}", flush=True)
    atomic_csv(OUTPUT_DIR / "ensemble_thresholds.csv",
               ["ensemble", "n_models", "threshold", "members"], summaries)


def main():
    if MODE not in ("calibrate", "ensemble", "both"):
        raise ValueError("MODE должен быть 'calibrate', 'ensemble' или 'both'")
    if ARCHITECTURE != "unetpp":
        raise ValueError("Калибровка поддерживает только U-Net++")
    if VAL_BATCH_SIZE < 1 or LOG_EVERY_BATCHES < 1:
        raise ValueError("Размер батча и период логирования должны быть положительными")
    members = selected_members()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Режим: {MODE}; устройство: {DEVICE}; моделей: {len(members)}", flush=True)
    if MODE in ("calibrate", "both"):
        run_calibration(members)
    if MODE in ("ensemble", "both"):
        run_ensembles(members)
    print("\nГОТОВО. Тестовые исследования не использовались.", flush=True)


if __name__ == "__main__":
    main()
