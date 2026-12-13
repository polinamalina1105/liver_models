"""Воспроизводит таблицы 11–15 по per-patient CSV и историям обучения."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

import numpy as np


ENCODERS = ("resnet50", "densenet201", "efficientnet_b4", "convnextv2_nano")
DISPLAY = {
    "resnet50": "ResNet50",
    "densenet201": "DenseNet201",
    "efficientnet_b4": "EfficientNet-B4",
    "convnextv2_nano": "ConvNeXtV2 Nano",
}
BOOTSTRAP_SAMPLES = 20_000
SEED = 42


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Не найден обязательный CSV: {path}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            raise ValueError(f"Пустой CSV или нет заголовка: {path}")
        return list(reader)


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_patients(path: Path, expected_ids: list[str] | None = None) -> dict[str, dict]:
    result = {}
    for row in read_csv(path):
        patient_id = row.get("patient_id", "").strip()
        if not patient_id or patient_id in result:
            raise ValueError(f"Пустой или повторный patient_id в {path}: {patient_id!r}")
        result[patient_id] = row
    if expected_ids is not None and set(result) != set(expected_ids):
        raise ValueError(f"Состав пациентов в {path} не совпадает с базовым Test CSV")
    return result


def metric(rows: dict[str, dict], patient_ids: list[str], key: str) -> np.ndarray:
    values = []
    for patient_id in patient_ids:
        value = rows[patient_id].get(key, "")
        if value == "":
            raise ValueError(f"Нет значения {key} для {patient_id}")
        number = float(value)
        if not np.isfinite(number):
            raise ValueError(f"Нефинитное значение {key} для {patient_id}")
        values.append(number)
    return np.asarray(values, dtype=np.float64)


def bootstrap_index(n: int) -> np.ndarray:
    if n < 1:
        raise ValueError("Нельзя выполнить bootstrap без пациентов")
    return np.random.RandomState(SEED).randint(0, n, (BOOTSTRAP_SAMPLES, n))


def mean_ci(values: np.ndarray, indices: np.ndarray) -> tuple[float, float, float]:
    samples = values[indices].mean(axis=1)
    low, high = np.percentile(samples, [2.5, 97.5])
    return float(values.mean()), float(low), float(high)


def fmt(value: float) -> str:
    return f"{value:.3f}".replace(".", ",")


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("ensemble/results"))
    parser.add_argument("--model-dir", type=Path, default=Path("ensemble"))
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser


def main() -> None:
    args = get_parser().parse_args()
    results_dir = args.results_dir
    model_dir = args.model_dir
    output_dir = args.output_dir or results_dir / "section5_tables"

    ensemble12 = load_patients(results_dir / "12_models_patients.csv")
    patient_ids = sorted(ensemble12)
    positives = [
        patient_id for patient_id in patient_ids
        if int(ensemble12[patient_id]["tumor_present"]) == 1
    ]
    if len(patient_ids) != 20 or len(positives) != 18:
        raise ValueError(
            f"Ожидался Test из 20 пациентов (18 с опухолью), найдено "
            f"{len(patient_ids)} ({len(positives)} положительных)"
        )
    tumor_ids = positives
    idx_tumor = bootstrap_index(len(tumor_ids))
    idx_all = bootstrap_index(len(patient_ids))

    singles = {}
    for encoder in ENCODERS:
        for fold in (1, 2, 3):
            key = (encoder, fold)
            name = f"test_12_models_{encoder}_fold_{fold}_patients.csv"
            singles[key] = load_patients(results_dir / name, patient_ids)

    table12 = []
    for encoder in ENCODERS:
        for fold in (1, 2, 3):
            rows = singles[(encoder, fold)]
            tumor = metric(rows, tumor_ids, "tumor_dice")
            liver = metric(rows, patient_ids, "liver_dice")
            table12.append({
                "encoder": DISPLAY[encoder],
                "fold": fold,
                "tumor_dice": float(tumor.mean()),
                "tumor_ci_low": float(np.percentile(tumor[idx_tumor].mean(axis=1), 2.5)),
                "tumor_ci_high": float(np.percentile(tumor[idx_tumor].mean(axis=1), 97.5)),
                "liver_dice": float(liver.mean()),
                "tumor_precision": float(metric(rows, tumor_ids, "tumor_precision").mean()),
                "tumor_recall": float(metric(rows, tumor_ids, "tumor_recall").mean()),
            })

    protocol_fields = (
        "max_epochs", "early_stop_patience", "scheduler_patience",
        "batch_size", "accumulation_steps", "samples_per_epoch",
        "sampling_proportions", "lr_encoder", "lr_decoder", "weight_decay",
        "ce_class_weights", "loss_weights", "seed", "image_size",
        "hu_window", "context_slices",
    )
    table10 = []
    for encoder in ENCODERS:
        for fold in (1, 2, 3):
            config_path = model_dir / encoder / f"fold_{fold}" / "config.json"
            with config_path.open(encoding="utf-8-sig") as stream:
                config = json.load(stream)
            table10.append({
                "encoder": DISPLAY[encoder],
                "fold": fold,
                **{
                    key: json.dumps(config.get(key), ensure_ascii=False)
                    if isinstance(config.get(key), (list, dict))
                    else config.get(key, "")
                    for key in protocol_fields
                },
            })

    ensembles = {
        "Среднее одиночных": None,
        **{f"3 модели, {DISPLAY[e]}": load_patients(
            results_dir / f"3_{e}_patients.csv", patient_ids
        ) for e in ENCODERS},
        "4 модели, fold 1": load_patients(
            results_dir / "4_models_fold1_patients.csv", patient_ids
        ),
        "12 моделей": ensemble12,
    }

    single_tumor_matrix = np.stack([
        metric(singles[(encoder, fold)], tumor_ids, "tumor_dice")
        for encoder in ENCODERS for fold in (1, 2, 3)
    ])
    single_liver_matrix = np.stack([
        metric(singles[(encoder, fold)], patient_ids, "liver_dice")
        for encoder in ENCODERS for fold in (1, 2, 3)
    ])
    table13 = []
    vectors = {}
    for name, rows in ensembles.items():
        if rows is None:
            tumor_values = single_tumor_matrix.mean(axis=0)
            liver_values = single_liver_matrix.mean(axis=0)
        else:
            tumor_values = metric(rows, tumor_ids, "tumor_dice")
            liver_values = metric(rows, patient_ids, "liver_dice")
        vectors[name] = tumor_values
        tumor_mean, tumor_low, tumor_high = mean_ci(tumor_values, idx_tumor)
        liver_mean, liver_low, liver_high = mean_ci(liver_values, idx_all)
        table13.append({
            "variant": name,
            "n_models": 12 if name == "Среднее одиночных" else (
                3 if name.startswith("3 модели") else (
                    4 if name.startswith("4 модели") else 12
                )
            ),
            "tumor_dice": tumor_mean,
            "tumor_ci_low": tumor_low,
            "tumor_ci_high": tumor_high,
            "liver_dice": liver_mean,
            "liver_ci_low": liver_low,
            "liver_ci_high": liver_high,
        })

    # Table 14: paired bootstrap over the same 18 tumor-positive patients.
    fold1_ids = tumor_ids
    fold1_single = np.stack([
        metric(singles[(encoder, 1)], fold1_ids, "tumor_dice") for encoder in ENCODERS
    ]).mean(axis=0)
    mean_threefold_ensembles = np.stack([
        vectors[f"3 модели, {DISPLAY[encoder]}"] for encoder in ENCODERS
    ]).mean(axis=0)
    best_key = max(
        singles,
        key=lambda key: float(metric(singles[key], tumor_ids, "tumor_dice").mean()),
    )
    best_fold1_encoder = max(
        ENCODERS,
        key=lambda encoder: float(
            metric(singles[(encoder, 1)], tumor_ids, "tumor_dice").mean()
        ),
    )
    paired_differences = [
        ("4 энкодера (fold 1) − среднее четырёх одиночных fold 1",
         vectors["4 модели, fold 1"] - fold1_single),
        (f"4 энкодера (fold 1) − лучшая модель fold 1 ({DISPLAY[best_fold1_encoder]})",
         vectors["4 модели, fold 1"] - metric(
             singles[(best_fold1_encoder, 1)], tumor_ids, "tumor_dice"
         )),
        ("4 энкодера (fold 1) − среднее одноэнкодерных ансамблей",
         vectors["4 модели, fold 1"] - mean_threefold_ensembles),
        ("12 моделей − 4 энкодера (fold 1)",
         vectors["12 моделей"] - vectors["4 модели, fold 1"]),
        ("12 моделей − среднее одиночных",
         vectors["12 моделей"] - vectors["Среднее одиночных"]),
        (f"12 моделей − лучшая одиночная ({DISPLAY[best_key[0]]}, fold {best_key[1]})",
         vectors["12 моделей"] - metric(singles[best_key], tumor_ids, "tumor_dice")),
    ]
    table14 = []
    for comparison, difference in paired_differences:
        mean, low, high = mean_ci(difference, idx_tumor)
        table14.append({
            "comparison": comparison,
            "difference": mean,
            "ci_low": low,
            "ci_high": high,
        })

    tumor12 = vectors["12 моделей"]
    liver12 = metric(ensemble12, patient_ids, "liver_dice")
    tumor12_mean, tumor12_low, tumor12_high = mean_ci(tumor12, idx_tumor)
    liver12_mean, liver12_low, liver12_high = mean_ci(liver12, idx_all)
    gain = vectors["12 моделей"] - vectors["Среднее одиночных"]
    gain_mean, gain_low, gain_high = mean_ci(gain, idx_tumor)
    table15 = [
        {
            "metric": "Dice опухоли (18 пациентов)",
            "requirement": ">= 0.70",
            "result": f"{fmt(tumor12_mean)} ({fmt(tumor12_low)}–{fmt(tumor12_high)})",
            "point_estimate_met": tumor12_mean >= 0.70,
            "ci_lower_bound_met": tumor12_low >= 0.70,
        },
        {
            "metric": "Dice печени (20 пациентов)",
            "requirement": ">= 0.96",
            "result": f"{fmt(liver12_mean)} ({fmt(liver12_low)}–{fmt(liver12_high)})",
            "point_estimate_met": liver12_mean >= 0.96,
            "ci_lower_bound_met": liver12_low >= 0.96,
        },
        {
            "metric": "Прирост Dice опухоли к среднему одиночных",
            "requirement": ">= 0.05",
            "result": f"{fmt(gain_mean)} ({fmt(gain_low)}–{fmt(gain_high)})",
            "point_estimate_met": gain_mean >= 0.05,
            "ci_lower_bound_met": gain_low >= 0.05,
        },
    ]

    table11 = []
    for encoder in ENCODERS:
        epoch_counts = []
        for fold in (1, 2, 3):
            history = model_dir / encoder / f"fold_{fold}" / "history.csv"
            rows = read_csv(history)
            epochs = {int(row["epoch"]) for row in rows if row.get("epoch", "").strip()}
            if not epochs:
                raise ValueError(f"Нет эпох в истории обучения: {history}")
            epoch_counts.append(len(epochs))
        table11.append({
            "encoder": DISPLAY[encoder],
            "fold_1": epoch_counts[0],
            "fold_2": epoch_counts[1],
            "fold_3": epoch_counts[2],
            "mean_epochs": statistics.mean(epoch_counts),
            "sd_epochs": statistics.stdev(epoch_counts),
        })

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "table10_training_config.csv", table10, list(table10[0]))
    write_csv(output_dir / "table11_epochs.csv", table11, list(table11[0]))
    write_csv(output_dir / "table12_single_models.csv", table12, list(table12[0]))
    write_csv(output_dir / "table13_ensembles.csv", table13, list(table13[0]))
    write_csv(output_dir / "table14_paired_differences.csv", table14, list(table14[0]))
    write_csv(output_dir / "table15_acceptance.csv", table15, list(table15[0]))

    print("Таблицы 11–15 сформированы.")
    print(f"12 моделей: Dice опухоли {fmt(tumor12_mean)} "
          f"({fmt(tumor12_low)}–{fmt(tumor12_high)}); "
          f"Dice печени {fmt(liver12_mean)} ({fmt(liver12_low)}–{fmt(liver12_high)})")
    print(f"Прирост над средним одиночных: {fmt(gain_mean)} "
          f"({fmt(gain_low)}–{fmt(gain_high)})")
    print(f"CSV: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
