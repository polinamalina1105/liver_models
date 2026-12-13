# -*- coding: utf-8 -*-
"""Тестирование одиночных моделей по списку или произвольного soft-voting ансамбля.

Разместите рядом с run_experiment.py, calibrate_ensemble.py и папкой core/.
Запуск: python evaluate_test.py

Читает ТОЛЬКО тестовые ID из dataset_index/folds3.json (20 исследований).
По умолчанию читает веса из ensemble/<encoder>/fold_<k>/best_model.pth;
полный pipeline задаёт путь experiments/<experiment_id>/unetpp/.
Порог: 0.5 либо среднее лучших Val-порогов участников из thresholds.csv.
Усредняет P(class) от softmax, а не готовые бинарные маски.
В режиме single каждая модель оценивается ОТДЕЛЬНО, без ансамблирования.
Сохраняет <results_dir>/<run_name>_summary.csv и _patients.csv.

ВАЖНО: тест является независимой финальной оценкой. Не выбирайте лучший
ансамбль/порог по результатам многократных тестирований на Test.
"""
from __future__ import annotations

import csv
import gc
import json
import os
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from core.config import ENCODERS, file_sha256, fold_lists, read_json, write_json
from core.data import (
    RamVolumes, SliceDataset, load_one_volume, read_index, read_ms_paths,
)
from core.metrics import MetricsCollector
from core.models import create_model

# =============================================================================
# НАСТРОЙКИ -- редактируйте этот блок.
# =============================================================================
PROJECT_DIR = Path(__file__).resolve().parent
ENSEMBLE_DIR = Path(os.environ.get("LIVER_MODEL_DIR", PROJECT_DIR / "ensemble"))
RESULTS_DIR = Path(os.environ.get("LIVER_RESULTS_DIR", ENSEMBLE_DIR / "results"))
FOLDS_FILE = Path(os.environ.get(
    "LIVER_FOLDS_FILE", PROJECT_DIR / "dataset_index" / "folds3.json"
))

# Режимы: "single" -- каждая пара отдельно; "ensemble" -- все пары вместе.
TEST_MODE = os.environ.get("LIVER_TEST_MODE", "single")

# Любое количество уникальных пар (имя энкодера, номер фолда).
# Веса: ensemble/<encoder>/fold_<n>/best_model.pth
# Одну модель: [("efficientnet_b4", 1)]
# Три фолда одного энкодера: [("efficientnet_b4", 1), (..., 2), (..., 3)]
# Произвольный ансамбль: пары разных энкодеров и фолдов в одном списке.
MODELS_TO_TEST = [
    ("resnet50", 1), ("resnet50", 2), ("resnet50", 3),
    ("densenet201", 1), ("densenet201", 2), ("densenet201", 3),
    ("efficientnet_b4", 1), ("efficientnet_b4", 2), ("efficientnet_b4", 3),
    ("convnextv2_nano", 1), ("convnextv2_nano", 2), ("convnextv2_nano", 3),
]

# "calibrated" -- среднее оптимальных Val-порогов из thresholds.csv.
# "fixed" -- значение FIXED_THRESHOLD (по умолчанию 0.5).
THRESHOLD_MODE = os.environ.get("LIVER_THRESHOLD_MODE", "calibrated")
FIXED_THRESHOLD = 0.5

# Имя запуска используется для именования CSV в RESULTS_DIR.
RESULT_NAME = os.environ.get("LIVER_RESULT_NAME", "test_12_models")
# В single создаются имена test_12_models_<encoder>_fold_<n>.
# Дополнительно сводный файл test_12_models_all_models.csv.
OVERWRITE_RESULTS = os.environ.get("LIVER_OVERWRITE_RESULTS", "").lower() in ("1", "true", "yes")
SKIP_EXISTING_RESULTS = False

BATCH_SIZE = int(os.environ.get("LIVER_TEST_BATCH_SIZE", "4"))
LOG_EVERY_BATCHES = int(os.environ.get("LIVER_LOG_EVERY_BATCHES", "250"))
DEVICE = os.environ.get("LIVER_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
# Перепроверять соответствие CSV конкретным весам, если best_threshold.json
# содержит checkpoint_sha256. Это требует чтения файла весов с диска.
VERIFY_CALIBRATION_HASH = True
# =============================================================================

SUMMARY_COLUMNS = [
    "run_name", "date", "n_models", "members", "threshold_mode", "threshold",
    "n_test_patients", "n_tumor_patients", "liver_dice", "tumor_precision",
    "tumor_recall", "tumor_dice",
]
PATIENT_COLUMNS = [
    "patient_id", "tumor_present", "liver_dice", "tumor_precision",
    "tumor_recall", "tumor_dice", "liver_tp", "liver_fp", "liver_fn",
    "tumor_tp", "tumor_fp", "tumor_fn",
]


@dataclass
class EnsembleMember:
    encoder: str
    fold: int
    checkpoint_path: Path
    architecture: str
    config: dict
    val_threshold: float | None
    model: torch.nn.Module | None = None

    @property
    def name(self) -> str:
        return f"{self.encoder}/fold_{self.fold}"


def selected_pairs() -> list[tuple[str, int]]:
    pairs = [tuple(p) for p in MODELS_TO_TEST]
    if not pairs:
        raise ValueError("MODELS_TO_TEST не должен быть пустым")
    if len(set(pairs)) != len(pairs):
        raise ValueError("В MODELS_TO_TEST повторяется одна и та же модель/фолд")
    for encoder, fold in pairs:
        if not isinstance(encoder, str) or not encoder or fold not in (1, 2, 3):
            raise ValueError(f"Некорректная пара: {(encoder, fold)}")
        if encoder not in ENCODERS:
            raise ValueError(f"{encoder} отсутствует в core.config.ENCODERS")
    return pairs


def should_run_with_existing_outputs(paths: list[Path]) -> bool:
    existing = [path for path in paths if path.exists()]
    if not existing or OVERWRITE_RESULTS:
        return True
    complete = all(path.is_file() and path.stat().st_size > 0 for path in paths)
    if SKIP_EXISTING_RESULTS and complete:
        print(f"SKIP: полный набор результатов уже существует ({len(existing)} файлов)")
        return False
    raise FileExistsError(
        "Найдены существующие или частичные результаты. Укажите другое имя запуска "
        "либо LIVER_OVERWRITE_RESULTS=1 для явной перезаписи:\n"
        + "\n".join(map(str, existing))
    )


def read_val_threshold(model_dir: Path) -> float:
    """Та же логика, что в calibrate_ensemble.py: max Dice опухоли, tie -> max t."""
    path = model_dir / "thresholds.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Нет {path}. Сначала запустите calibrate_ensemble.py")
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"Пустой CSV калибровки: {path}")
    try:
        best = max(rows, key=lambda row: (
            float(row["tumor_macro_dice"]), float(row["threshold"])
        ))
        threshold = float(best["threshold"])
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError(f"Неверный формат CSV: {path}") from exc
    if not 0 < threshold < 1 or not np.isfinite(threshold):
        raise ValueError(f"Недопустимый порог {threshold} в {path}")
    return threshold


def verify_threshold_provenance(model_dir: Path, checkpoint_path: Path,
                                encoder: str, fold: int, architecture: str) -> None:
    """Если рядом есть метаданные калибровки, они должны совпадать с весами."""
    path = model_dir / "best_threshold.json"
    if not path.is_file():
        return  # CSV достаточно для определения порога
    metadata = read_json(path)
    for key, expected in (("encoder", encoder), ("fold", fold),
                          ("architecture", architecture)):
        if key in metadata and metadata[key] != expected:
            raise ValueError(f"{path}: {key}={metadata[key]!r}, ожидалось {expected!r}")
    if "fold_sha256" in metadata and metadata["fold_sha256"] != file_sha256(FOLDS_FILE):
        raise ValueError(f"{path}: folds3.json изменился после калибровки")
    if VERIFY_CALIBRATION_HASH and "checkpoint_sha256" in metadata:
        if metadata["checkpoint_sha256"] != file_sha256(checkpoint_path):
            raise ValueError(f"{path}: порог относится к другим весам!")


def load_member_spec(encoder: str, fold: int, test_ids: list[str]) -> EnsembleMember:
    directory = ENSEMBLE_DIR / encoder / f"fold_{fold}"
    path = directory / "best_model.pth"
    if not path.is_file():
        raise FileNotFoundError(f"Модель не найдена: {path}")

    # Проверяем заголовок чекпойнта, не создавая модель и не занимая GPU.
    # Чекпойнты созданы собственным train_model.py и являются доверенными.
    # В метаданных могут присутствовать numpy scalar, несовместимые с weights_only=True.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    for key, expected in (("encoder", encoder), ("fold", fold)):
        if checkpoint.get(key) != expected:
            raise ValueError(f"{path}: {key}={checkpoint.get(key)!r}, ожидалось {expected!r}")
    architecture = checkpoint.get("architecture")
    if architecture != "unetpp":
        raise ValueError(f"Неизвестная архитектура в {path}: {architecture!r}")
    if checkpoint.get("encoder_timm_name") != ENCODERS[encoder]:
        raise ValueError(f"{path}: текущий timm-энкодер не совпадает с обучением")
    if checkpoint.get("fold_sha256") != file_sha256(FOLDS_FILE):
        raise ValueError(f"{path}: folds3.json изменился с момента обучения")

    _, val_ids, actual_test_ids, split_hash = fold_lists(FOLDS_FILE, fold)
    if checkpoint.get("split_hash") != split_hash:
        raise ValueError(f"{path}: состав Train/Val/Test отличается от checkpoint")
    if set(test_ids) != set(actual_test_ids) or set(test_ids) & set(val_ids):
        raise ValueError(f"{path}: некорректный/пересекающийся Test")

    config = checkpoint.get("config")
    if not isinstance(config, dict):
        raise ValueError(f"{path}: отсутствует config")
    config = dict(config)
    if os.environ.get("LIVER_DATA_DIR"):
        config["data_dir"] = os.environ["LIVER_DATA_DIR"]
    if os.environ.get("LIVER_INDEX_DIR"):
        config["index_dir"] = os.environ["LIVER_INDEX_DIR"]
    for name in ("data_dir", "index_dir", "image_size", "hu_window", "context_slices"):
        if name not in config:
            raise ValueError(f"{path}: в конфигурации нет {name}")
    if int(config["context_slices"]) not in (1, 3):
        raise ValueError(f"{path}: context_slices должен быть 1 или 3")

    threshold = None
    if THRESHOLD_MODE == "calibrated":
        threshold = read_val_threshold(directory)
        verify_threshold_provenance(directory, path, encoder, fold, architecture)
    del checkpoint
    return EnsembleMember(encoder, fold, path, architecture, config, threshold)


def validate_compatibility(members: list[EnsembleMember]) -> None:
    """Общие Test/GT, одинаковое разрешение выхода; окно HU и контекст могут отличаться."""
    reference = members[0].config
    ref_data = Path(reference["data_dir"]).resolve()
    ref_index = Path(reference["index_dir"]).resolve()
    ref_size = int(reference["image_size"])
    for member in members:
        cfg = member.config
        if Path(cfg["data_dir"]).resolve() != ref_data:
            raise ValueError(f"Разные датасеты в ансамбле: {member.name}")
        if Path(cfg["index_dir"]).resolve() != ref_index:
            raise ValueError(f"Разные индексы срезов в ансамбле: {member.name}")
        if int(cfg["image_size"]) != ref_size:
            raise ValueError(f"Разные размеры изображений в ансамбле: {member.name}")
    if ref_size <= 0:
        raise ValueError("image_size <= 0")


def test_threshold(members: list[EnsembleMember]) -> float:
    if THRESHOLD_MODE == "fixed":
        threshold = float(FIXED_THRESHOLD)
    else:
        thresholds = [m.val_threshold for m in members]
        if any(v is None for v in thresholds):
            raise ValueError("Для одной из моделей не найден калиброванный порог")
        threshold = float(sum(thresholds) / len(thresholds))
    if not np.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError(f"Некорректный итоговый порог {threshold}")
    return threshold


def load_cpu_models(members: list[EnsembleMember]) -> None:
    """Все веса держим в оперативной памяти; на GPU -- строго один энкодер."""
    for member in members:
        print(f"Загружаем {member.name} ({member.architecture}) на CPU...", flush=True)
        checkpoint = torch.load(member.checkpoint_path, map_location="cpu", weights_only=False)
        model = create_model(member.architecture, member.encoder, pretrained=False)
        model.load_state_dict(checkpoint["model"], strict=True)
        model.eval()
        member.model = model
        del checkpoint


@torch.inference_mode()
def infer_patient(member: EnsembleMember, pid: str, records: dict,
                  image: np.ndarray, gt: np.ndarray,
                  sum_probabilities: np.ndarray, device: torch.device) -> None:
    """Предсказать все срезы одного исследования; суммировать P(0),P(1),P(2)."""
    ram = RamVolumes()
    ram.images[pid] = image
    ram.masks[pid] = gt
    dataset = SliceDataset([pid], records, ram, augment=False,
                           context_slices=int(member.config["context_slices"]))
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0,
                        pin_memory=(device.type == "cuda"))
    model = member.model
    if model is None:
        raise RuntimeError(f"Модель {member.name} ещё не загружена")
    model.to(device)
    model.eval()
    offset = 0
    try:
        for batch_no, (x, _y, pids) in enumerate(loader, 1):
            if any(value != pid for value in pids):
                raise RuntimeError("Срезы из разных пациентов в одном цикле")
            x = x.to(device, non_blocking=True)
            if device.type == "cuda" and torch.cuda.is_bf16_supported():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(x)
            else:
                logits = model(x)
            if logits.ndim != 4 or logits.shape[1] != 3:
                raise ValueError(f"Выход {member.name} не имеет трёх классов")
            probs = torch.softmax(logits.float(), dim=1).cpu().numpy()
            end = offset + probs.shape[0]
            if probs.shape != sum_probabilities[offset:end].shape:
                raise ValueError(f"Размер выхода {member.name} не совпадает с 512x512")
            sum_probabilities[offset:end] += probs
            offset = end
            if batch_no % LOG_EVERY_BATCHES == 0 or batch_no == len(loader):
                print(f"    {member.name}: {batch_no}/{len(loader)} батчей", flush=True)
    finally:
        model.to("cpu")
        if device.type == "cuda":
            torch.cuda.empty_cache()
        del loader, dataset, ram
    if offset != len(gt):
        raise RuntimeError(f"Не все срезы оценены: {member.name}, {pid}, {offset}/{len(gt)}")


def finish_patient(pid: str, sum_probabilities: np.ndarray,
                   mask: np.ndarray, n_models: int, threshold: float,
                   collector: MetricsCollector) -> None:
    """Порог применяем ПОСЛЕ усреднения; GT не используется для выбора порога."""
    z_count = len(mask)
    for start in range(0, z_count, BATCH_SIZE):
        end = min(start + BATCH_SIZE, z_count)
        # Деление на n_models делает софт-вотинг (равные веса).
        p = sum_probabilities[start:end] / n_models
        tumor = p[:, 2] >= threshold
        # Совпадает с правилом calibrate_ensemble.py.
        liver = ~tumor & (p[:, 1] > p[:, 0])
        pred = np.zeros(tumor.shape, dtype=np.uint8)
        pred[liver] = 1
        pred[tumor] = 2
        collector.update(torch.from_numpy(pred),
                         torch.from_numpy(mask[start:end].astype(np.int64)),
                         [pid] * (end - start))


def atomic_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        with temporary.open("w", newline="", encoding="utf-8-sig") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_results(collector: MetricsCollector, members: list[EnsembleMember],
                  threshold: float, test_ids: list[str], run_name: str) -> dict:
    results_dir = RESULTS_DIR
    summary_path = results_dir / f"{run_name}_summary.csv"
    patients_path = results_dir / f"{run_name}_patients.csv"
    config_path = results_dir / f"{run_name}_config.json"

    s = collector.summary()
    rows = []
    for r in collector.patient_rows():
        tumor_present = bool(r["tumor_present"])
        rows.append({
            "patient_id": r["patient_id"],
            "tumor_present": int(tumor_present),
            "liver_dice": r["liver_dice"],
            "tumor_precision": r["tumor_precision"] if tumor_present else "",
            "tumor_recall": r["tumor_recall"] if tumor_present else "",
            "tumor_dice": r["tumor_dice"] if tumor_present else "",
            **{k: r[k] for k in ("liver_tp", "liver_fp", "liver_fn",
                                    "tumor_tp", "tumor_fp", "tumor_fn")},
        })
    summary = {
        "run_name": run_name,
        "date": datetime.now().isoformat(timespec="seconds"),
        "n_models": len(members),
        "members": "; ".join(m.name for m in members),
        "threshold_mode": THRESHOLD_MODE,
        "threshold": threshold,
        "n_test_patients": len(test_ids),
        "n_tumor_patients": int(s["n_tumor_patients"]),
        "liver_dice": s["liver_macro_dice"],
        "tumor_precision": s["tumor_macro_precision"],
        "tumor_recall": s["tumor_macro_recall"],
        "tumor_dice": s["tumor_macro_dice"],
    }
    # Пишем только после успешного тестирования ВСЕХ 20 исследований.
    atomic_csv(summary_path, SUMMARY_COLUMNS, [summary])
    atomic_csv(patients_path, PATIENT_COLUMNS, rows)
    write_json(config_path, {
        "run_name": run_name,
        "threshold_mode": THRESHOLD_MODE,
        "fixed_threshold": FIXED_THRESHOLD if THRESHOLD_MODE == "fixed" else None,
        "ensemble_threshold": threshold,
        "threshold_rule": "p2>=t -> tumor; else p1>p0 -> liver; else background",
        "ensemble_rule": "arithmetic_mean_softmax_probabilities",
        "metrics": "patient_macro; tumor metrics only on GT tumor-positive patients",
        "test_ids": list(test_ids),
        "folds_sha256": file_sha256(FOLDS_FILE),
        "members": [
            {"encoder": m.encoder, "fold": m.fold, "architecture": m.architecture,
             "val_threshold": m.val_threshold, "checkpoint": str(m.checkpoint_path)}
            for m in members
        ],
        "results": summary,
    })
    print("\nРЕЗУЛЬТАТ TEST (макро по пациентам):", flush=True)
    print(f"  Dice печени:       {summary['liver_dice']:.5f}")
    print(f"  Precision опухоли: {summary['tumor_precision']:.5f}")
    print(f"  Recall опухоли:    {summary['tumor_recall']:.5f}")
    print(f"  Dice опухоли:      {summary['tumor_dice']:.5f}")
    print(f"CSV: {summary_path}")
    print(f"CSV пациентов: {patients_path}")
    return summary


def run_one_test(members: list[EnsembleMember], test_ids: list[str],
                 run_name: str) -> dict:
    """Один независимый запуск: либо одна модель, либо один ансамбль."""
    validate_compatibility(members)
    threshold = test_threshold(members)
    print("\n" + "=" * 75)
    print(f"Тест: {run_name}")
    print("Состав:", ", ".join(m.name for m in members))
    if THRESHOLD_MODE == "calibrated":
        print("Val-пороги:", ", ".join(f"{m.name}: {m.val_threshold:.2f}" for m in members))
    print(f"Порог: {threshold:.6f}; режим={THRESHOLD_MODE}")
    print(f"TEST: {len(test_ids)} КТ; устройство: {DEVICE}", flush=True)

    device = torch.device(DEVICE)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    reference = members[0].config
    paths = read_ms_paths(Path(reference["data_dir"]))
    index = read_index(Path(reference["index_dir"]), test_ids)

    load_cpu_models(members)
    collector = MetricsCollector(test_ids)
    try:
        for patient_no, pid in enumerate(test_ids, 1):
            print(f"\nTEST пациент {patient_no}/{len(test_ids)}: {pid}", flush=True)
            volumes = {}
            mask = None
            for member in members:
                window = tuple(float(v) for v in member.config["hu_window"])
                if window not in volumes:
                    image, gt = load_one_volume(
                        pid, paths, index[pid], int(member.config["image_size"]), window
                    )
                    if mask is not None and not np.array_equal(mask, gt):
                        raise RuntimeError(f"GT различаются между конфигурациями: {pid}")
                    mask = gt
                    volumes[window] = image
            if mask is None:
                raise RuntimeError(f"Нет GT у {pid}")
            z, height, width = mask.shape
            summed = np.zeros((z, 3, height, width), dtype=np.float32)
            try:
                for member in members:
                    window = tuple(float(v) for v in member.config["hu_window"])
                    infer_patient(member, pid, index, volumes[window], mask,
                                  summed, device)
                finish_patient(pid, summed, mask, len(members), threshold, collector)
                row = collector.patient_rows()[test_ids.index(pid)]
                print(f"  Итог {pid}: liver Dice={row['liver_dice']:.5f}; "
                      f"tumor Dice={row['tumor_dice']:.5f}; "
                      f"tumor present={row['tumor_present']}", flush=True)
            finally:
                del summed, volumes, mask
                gc.collect()
    finally:
        for member in members:
            member.model = None
        if device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()
    return write_results(collector, members, threshold, test_ids, run_name)


def main() -> None:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", RESULT_NAME):
        raise ValueError("RESULT_NAME: только латиница, цифры, _ или -")
    if TEST_MODE not in ("single", "ensemble"):
        raise ValueError("TEST_MODE: 'single' или 'ensemble'")
    if THRESHOLD_MODE not in ("calibrated", "fixed"):
        raise ValueError("THRESHOLD_MODE: 'calibrated' либо 'fixed'")
    if BATCH_SIZE < 1 or LOG_EVERY_BATCHES < 1:
        raise ValueError("BATCH_SIZE и LOG_EVERY_BATCHES должны быть >= 1")

    pairs = selected_pairs()
    _, _, test_ids, _ = fold_lists(FOLDS_FILE, 1)
    if len(test_ids) != 20:
        raise ValueError(f"Ожидалось 20 тестовых пациентов, получили {len(test_ids)}")

    # В single каждый участник образует СОБСТВЕННЫЙ запуск.
    groups = (
        [(f"{RESULT_NAME}_{enc}_fold_{fold}", [(enc, fold)]) for enc, fold in pairs]
        if TEST_MODE == "single"
        else [(RESULT_NAME, pairs)]
    )
    results_dir = RESULTS_DIR
    all_outputs = [
        results_dir / f"{name}_{suffix}"
        for name, _ in groups
        for suffix in ("summary.csv", "patients.csv", "config.json")
    ]
    combined_path = results_dir / f"{RESULT_NAME}_all_models.csv"
    if TEST_MODE == "single":
        all_outputs.append(combined_path)
    if not should_run_with_existing_outputs(all_outputs):
        return

    # Проверим ВСЕ исходные файлы до долгого инференса.
    print(f"Режим: {TEST_MODE}; запусков: {len(groups)}; тестовых пациентов: {len(test_ids)}")
    member_specs = {
        (enc, fold): load_member_spec(enc, fold, test_ids)
        for enc, fold in pairs
    }
    summary_rows = []
    for n, (run_name, group_pairs) in enumerate(groups, 1):
        print(f"\nЗапуск {n}/{len(groups)}")
        members = [member_specs[pair] for pair in group_pairs]
        summary_rows.append(run_one_test(members, test_ids, run_name))

    if TEST_MODE == "single":
        atomic_csv(combined_path, SUMMARY_COLUMNS, summary_rows)
        print(f"\nОбщая таблица всех {len(groups)} моделей: {combined_path}")
    print("\nТестирование завершено.")


if __name__ == "__main__":
    main()