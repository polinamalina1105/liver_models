"""Re-evaluate the report's saved U-Net++ checkpoints and rebuild its outputs."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import torch

from core.config import digest_json, file_sha256, write_json


PROJECT_DIR = Path(__file__).resolve().parent
ENCODERS = ("resnet50", "densenet201", "efficientnet_b4", "convnextv2_nano")
FOLDS = (1, 2, 3)


def resolve_device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cpu":
        return requested
    if requested.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                "Выбран CUDA, но GPU не виден контейнеру; выберите LIVER_DEVICE=auto или cpu."
            )
        return requested
    raise ValueError("LIVER_DEVICE должен быть auto, cpu или cuda[:индекс].")


def run_script(name: str, *args: str) -> None:
    subprocess.run(
        [sys.executable, str(PROJECT_DIR / name), *args],
        cwd=PROJECT_DIR,
        check=True,
    )


def validate_weights(model_dir: Path) -> list[Path]:
    required = []
    for encoder in ENCODERS:
        for fold in FOLDS:
            run_dir = model_dir / encoder / f"fold_{fold}"
            required.extend(
                run_dir / name
                for name in (
                    "best_model.pth",
                    "config.json",
                    "history.csv",
                    "thresholds.csv",
                    "best_threshold.json",
                )
            )
    missing = [path for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Не хватает файлов комплекта обученных моделей. Распакуйте архив "
            "в корень проекта так, чтобы появились папки weights/<encoder>/fold_<n>:\n"
            + "\n".join(map(str, missing))
        )
    return required


def input_fingerprint(
    model_dir: Path,
    input_files: list[Path],
    dataset_file: Path,
    index_file: Path,
    folds_file: Path,
) -> str:
    code_files = [
        *PROJECT_DIR.glob("*.py"),
        *(PROJECT_DIR / "core").glob("*.py"),
        PROJECT_DIR / "requirements.txt",
        PROJECT_DIR / "Dockerfile",
        PROJECT_DIR / "compose.yaml",
    ]
    code_files = sorted(path for path in code_files if path.is_file())
    return digest_json({
        "model_dir": str(model_dir.resolve()),
        "models": {
            path.relative_to(model_dir).as_posix(): file_sha256(path)
            for path in input_files
        },
        "dataset_json_sha256": file_sha256(dataset_file),
        "index_sha256": file_sha256(index_file),
        "folds_sha256": file_sha256(folds_file),
        "code_sha256": {
            path.relative_to(PROJECT_DIR).as_posix(): file_sha256(path)
            for path in code_files
        },
        "device": os.environ.get("LIVER_DEVICE", "auto"),
        "batch_size": os.environ.get("LIVER_TEST_BATCH_SIZE", "1"),
    })


def should_skip_completed_report(
    results_dir: Path, fingerprint: str, overwrite: bool
) -> bool:
    marker = results_dir / "evaluation_completed.json"
    if overwrite:
        return False
    if not marker.is_file():
        if results_dir.is_dir() and any(results_dir.iterdir()):
            raise FileExistsError(
                f"В {results_dir} уже есть выходные файлы без маркера завершения. "
                "Используйте новый LIVER_EXPERIMENT_ID или задайте "
                "LIVER_OVERWRITE_RESULTS=1 для явного перезапуска."
            )
        return False

    completed = json.loads(marker.read_text(encoding="utf-8"))
    if completed.get("input_fingerprint") != fingerprint:
        raise ValueError(
            "В папке результатов уже есть завершённый отчёт, но веса, данные или код "
            "изменились. Выберите новый LIVER_EXPERIMENT_ID либо задайте "
            "LIVER_OVERWRITE_RESULTS=1 для явного пересчёта."
        )
    print(
        "Проверка уже выполнена; сохранённые метрики и рисунки оставлены без изменений. "
        "Для пересчёта задайте LIVER_OVERWRITE_RESULTS=1.",
        flush=True,
    )
    return True


def main() -> None:
    data_dir = Path(os.environ.get("LIVER_DATA_DIR", PROJECT_DIR / "data" / "Task03_Liver"))
    index_dir = Path(os.environ.get("LIVER_INDEX_DIR", PROJECT_DIR / "dataset_index"))
    experiment_id = os.environ.get("LIVER_EXPERIMENT_ID", "section5_report_check")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", experiment_id):
        raise ValueError("LIVER_EXPERIMENT_ID: используйте только латиницу, цифры, _ или -")
    model_dir = Path(os.environ.get("LIVER_MODEL_DIR", PROJECT_DIR / "weights"))
    results_dir = Path(os.environ.get(
        "LIVER_RESULTS_DIR", PROJECT_DIR / "results" / experiment_id
    ))
    figures_dir = Path(os.environ.get("LIVER_FIGURES_DIR", results_dir / "figures"))
    stats_dir = Path(os.environ.get("LIVER_STATS_DIR", results_dir / "dataset_stats"))
    data_file = data_dir / "dataset.json"
    if not data_file.is_file():
        raise FileNotFoundError(
            f"Нет {data_file}. Распакуйте MSD в data/Task03_Liver."
        )
    device = resolve_device(os.environ.get("LIVER_DEVICE", "auto"))
    os.environ["LIVER_DEVICE"] = device
    input_files = validate_weights(model_dir)
    index_dir.mkdir(parents=True, exist_ok=True)

    os.environ["LIVER_DATA_DIR"] = str(data_dir.resolve())
    os.environ["LIVER_INDEX_DIR"] = str(index_dir.resolve())
    os.environ["LIVER_MODEL_DIR"] = str(model_dir.resolve())
    os.environ["LIVER_RESULTS_DIR"] = str(results_dir.resolve())
    os.environ["LIVER_FIGURES_DIR"] = str(figures_dir.resolve())
    os.environ["LIVER_STATS_DIR"] = str(stats_dir.resolve())

    run_script(
        "prepare_dataset.py", "--mode", "all",
        "--data-dir", str(data_dir), "--index-dir", str(index_dir),
    )
    index_file = index_dir / "slices_checkpoint.csv"
    if not index_file.is_file():
        index_file = index_dir / "slices_index.xlsx"
    folds_file = index_dir / "folds3.json"
    fingerprint = input_fingerprint(model_dir, input_files, data_file, index_file, folds_file)
    overwrite = os.environ.get("LIVER_OVERWRITE_RESULTS", "").lower() in ("1", "true", "yes")
    if should_skip_completed_report(results_dir, fingerprint, overwrite):
        return

    import evaluate_test

    evaluate_test.ENSEMBLE_DIR = model_dir
    evaluate_test.RESULTS_DIR = results_dir
    evaluate_test.FOLDS_FILE = folds_file
    evaluate_test.DEVICE = device
    evaluate_test.THRESHOLD_MODE = "calibrated"
    evaluate_test.OVERWRITE_RESULTS = overwrite
    evaluate_test.SKIP_EXISTING_RESULTS = not overwrite
    evaluate_test.MODELS_TO_TEST = [
        (encoder, fold) for encoder in ENCODERS for fold in FOLDS
    ]

    print(f"Устройство инференса: {device}; веса: {model_dir}", flush=True)
    evaluate_test.TEST_MODE = "single"
    evaluate_test.RESULT_NAME = "test_12_models"
    evaluate_test.main()

    groups = [
        (f"3_{encoder}", [(encoder, fold) for fold in FOLDS])
        for encoder in ENCODERS
    ]
    groups.extend((
        ("4_models_fold1", [(encoder, 1) for encoder in ENCODERS]),
        ("12_models", [(encoder, fold) for encoder in ENCODERS for fold in FOLDS]),
    ))
    evaluate_test.TEST_MODE = "ensemble"
    for name, members in groups:
        evaluate_test.RESULT_NAME = name
        evaluate_test.MODELS_TO_TEST = members
        evaluate_test.main()

    run_script("describe_dataset.py", str(index_dir), str(stats_dir))
    run_script("make_figures.py")
    run_script(
        "reproduce_section5.py",
        "--results-dir", str(results_dir),
        "--model-dir", str(model_dir),
        "--output-dir", str(results_dir / "section5_tables"),
    )
    write_json(results_dir / "evaluation_completed.json", {
        "experiment_id": experiment_id,
        "input_fingerprint": fingerprint,
        "device": device,
    })
    print(
        f"Готово. Таблицы: {results_dir / 'section5_tables'}; "
        f"рисунки: {figures_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
