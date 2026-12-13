"""Полный цикл эксперимента из раздела 5: CV, калибровка, Test, ансамбли и отчёты."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import torch

from core.config import ENCODERS, digest_json, read_json, write_json


PROJECT_DIR = Path(__file__).resolve().parent
REPORT_ENCODERS = ("resnet50", "densenet201", "efficientnet_b4", "convnextv2_nano")


def should_skip_completed_run(experiment_dir: Path, current_config: dict, overwrite: bool) -> bool:
    marker = experiment_dir / "pipeline_completed.json"
    if overwrite or not marker.is_file():
        return False
    config_path = experiment_dir / "experiment_config.json"
    if not config_path.is_file() or read_json(config_path) != current_config:
        raise ValueError(
            f"Сохранённая конфигурация эксперимента {experiment_dir.name} не совпадает "
            "с текущей. Выберите новый LIVER_EXPERIMENT_ID."
        )
    completed = read_json(marker)
    if completed.get("config_sha256") != digest_json(current_config):
        raise ValueError(
            f"Эксперимент {experiment_dir.name} уже завершён, но конфигурация изменилась. "
            "Выберите новый LIVER_EXPERIMENT_ID; для намеренного повторного расчёта "
            "того же эксперимента задайте LIVER_OVERWRITE_RESULTS=1."
        )
    print(
        f"Эксперимент {experiment_dir.name} уже завершён; существующие результаты "
        "оставлены без изменений. Для явного перерасчёта задайте "
        "LIVER_OVERWRITE_RESULTS=1.",
        flush=True,
    )
    return True


def should_run_calibration(outputs: list[Path], overwrite: bool) -> bool:
    existing = [path for path in outputs if path.is_file() and path.stat().st_size > 0]
    if overwrite or not existing:
        return True
    if len(existing) == len(outputs):
        print("Калибровка уже сохранена; существующие пороги оставлены без изменений.", flush=True)
        return False
    missing = [path for path in outputs if path not in existing]
    raise FileExistsError(
        "Найдены частичные результаты калибровки. Для явного пересчёта задайте "
        "LIVER_OVERWRITE_RESULTS=1:\n" + "\n".join(map(str, missing))
    )


def run_script(name: str, *args: str) -> None:
    subprocess.run(
        [sys.executable, str(PROJECT_DIR / name), *args],
        cwd=PROJECT_DIR,
        check=True,
    )


def main() -> None:
    data_dir = Path(os.environ.get("LIVER_DATA_DIR", PROJECT_DIR / "data" / "Task03_Liver"))
    index_dir = Path(os.environ.get("LIVER_INDEX_DIR", PROJECT_DIR / "dataset_index"))
    experiment_id = os.environ.get("LIVER_EXPERIMENT_ID", "section5_report_v1")
    architecture = "unetpp"
    encoders = tuple(
        value.strip() for value in os.environ.get(
            "LIVER_ENCODERS", ",".join(REPORT_ENCODERS)
        ).split(",") if value.strip()
    )
    folds = tuple(
        int(value.strip()) for value in os.environ.get("LIVER_FOLDS", "1,2,3").split(",")
        if value.strip()
    )
    if not data_dir.joinpath("dataset.json").is_file():
        raise FileNotFoundError(
            f"Не найден {data_dir / 'dataset.json'}. Распакуйте MSD Task03_Liver "
            "в data/Task03_Liver (см. README.md)."
        )
    if architecture != "unetpp" or encoders != REPORT_ENCODERS or folds != (1, 2, 3):
        raise ValueError(
            "pipeline.py воспроизводит протокол раздела 5: U-Net++, четыре "
            "заданных энкодера и фолды 1,2,3. Для других экспериментов используйте "
            "run_experiment.py отдельно."
        )
    if any(encoder not in ENCODERS for encoder in encoders):
        raise ValueError(f"Недоступные энкодеры: {encoders}")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError(
            "Для полного обучения нужен доступный CUDA GPU с BF16. "
            "CPU и Intel iGPU этим pipeline не поддерживаются."
        )

    experiments_dir = Path(os.environ.get("LIVER_EXPERIMENTS_DIR", PROJECT_DIR / "experiments"))
    experiment_dir = experiments_dir / experiment_id
    model_dir = Path(os.environ.get("LIVER_MODEL_DIR", experiment_dir / architecture))
    results_dir = Path(os.environ.get("LIVER_RESULTS_DIR", experiment_dir / "results"))
    figures_dir = Path(os.environ.get("LIVER_FIGURES_DIR", experiment_dir / "figures"))
    os.environ["LIVER_DATA_DIR"] = str(data_dir.resolve())
    os.environ["LIVER_INDEX_DIR"] = str(index_dir.resolve())
    os.environ["LIVER_EXPERIMENTS_DIR"] = str(
        experiments_dir.resolve()
    )
    os.environ["LIVER_MODEL_DIR"] = str(model_dir.resolve())
    os.environ["LIVER_RESULTS_DIR"] = str(results_dir.resolve())
    os.environ["LIVER_FIGURES_DIR"] = str(figures_dir.resolve())
    stats_dir = experiment_dir / "dataset_stats"
    os.environ["LIVER_STATS_DIR"] = str(stats_dir.resolve())
    os.environ["LIVER_ENCODERS"] = ",".join(encoders)
    os.environ["LIVER_FOLDS"] = ",".join(map(str, folds))

    print("1/6 Подготовка индекса и проверка фиксированного split", flush=True)
    run_script(
        "prepare_dataset.py", "--mode", "all",
        "--data-dir", str(data_dir), "--index-dir", str(index_dir),
    )

    from run_experiment import build_config

    current_config = build_config()
    overwrite_results = os.environ.get("LIVER_OVERWRITE_RESULTS", "").lower() in (
        "1", "true", "yes"
    )
    if should_skip_completed_run(experiment_dir, current_config, overwrite_results):
        return

    print("2/6 Обучение и валидация 12 моделей", flush=True)
    run_script("run_experiment.py")

    calibration_outputs = [
        path
        for encoder in encoders
        for fold in folds
        for path in (
            model_dir / encoder / f"fold_{fold}" / "thresholds.csv",
            model_dir / encoder / f"fold_{fold}" / "best_threshold.json",
        )
    ]
    calibration_outputs.extend((
        model_dir / "ensemble_thresholds.csv",
        model_dir / "all_selected.json",
    ))

    print("3/6 Калибровка порогов только на Val", flush=True)
    import calibrate_ensemble

    if should_run_calibration(calibration_outputs, overwrite_results):
        calibrate_ensemble.MODE = "both"
        calibrate_ensemble.ARCHITECTURE = architecture
        calibrate_ensemble.OUTPUT_DIR = model_dir
        calibrate_ensemble.INDEX_DIR = index_dir
        calibrate_ensemble.FOLDS_FILE = index_dir / "folds3.json"
        calibrate_ensemble.DATA_DIR_OVERRIDE = data_dir
        calibrate_ensemble.MODELS_AND_FOLDS = {encoder: list(folds) for encoder in encoders}
        calibrate_ensemble.DEVICE = os.environ.get("LIVER_DEVICE", "cuda")
        calibrate_ensemble.main()

    print("4/6 Инференс 12 одиночных моделей на закрытом Test", flush=True)
    import evaluate_test

    evaluate_test.ENSEMBLE_DIR = model_dir
    evaluate_test.RESULTS_DIR = results_dir
    evaluate_test.FOLDS_FILE = index_dir / "folds3.json"
    evaluate_test.DEVICE = os.environ.get("LIVER_DEVICE", "cuda")
    evaluate_test.THRESHOLD_MODE = "calibrated"
    evaluate_test.OVERWRITE_RESULTS = (
        os.environ.get("LIVER_OVERWRITE_RESULTS", "").lower() in ("1", "true", "yes")
    )
    evaluate_test.SKIP_EXISTING_RESULTS = not evaluate_test.OVERWRITE_RESULTS
    evaluate_test.MODELS_TO_TEST = [
        (encoder, fold) for encoder in encoders for fold in folds
    ]
    evaluate_test.TEST_MODE = "single"
    evaluate_test.RESULT_NAME = "test_12_models"
    evaluate_test.main()

    print("5/6 Инференс ансамблей: четыре энкодера, fold 1 и все 12 моделей", flush=True)
    groups = [
        (f"3_{encoder}", [(encoder, fold) for fold in folds])
        for encoder in encoders
    ]
    groups.extend([
        ("4_models_fold1", [(encoder, 1) for encoder in encoders]),
        ("12_models", [(encoder, fold) for encoder in encoders for fold in folds]),
    ])
    evaluate_test.TEST_MODE = "ensemble"
    for name, members in groups:
        evaluate_test.RESULT_NAME = name
        evaluate_test.MODELS_TO_TEST = members
        evaluate_test.main()

    print("6/6 Подготовка статистики, графиков и таблиц раздела 5", flush=True)
    run_script("describe_dataset.py", str(index_dir), str(stats_dir))
    run_script("make_figures.py")
    run_script(
        "reproduce_section5.py",
        "--results-dir", str(results_dir),
        "--model-dir", str(model_dir),
        "--output-dir", str(results_dir / "section5_tables"),
    )
    write_json(experiment_dir / "pipeline_completed.json", {
        "experiment_id": experiment_id,
        "config_sha256": digest_json(current_config),
    })
    print(f"Готово. Модели: {model_dir}; результаты: {results_dir}", flush=True)


if __name__ == "__main__":
    main()
