# -*- coding: utf-8 -*-
"""Главный управляющий скрипт: запускает выбранные энкодеры и фолды.

python run_experiment.py
Для полного протокола с Test используйте pipeline.py: он запускается только
после завершения всей кросс-валидации.
"""
from __future__ import annotations
import csv
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from core.config import ENCODERS as ENCODER_TIMM, digest_json, file_sha256, model_run_dir, read_json, validate_folds, write_json

# ============================================================================
# НАСТРОЙКИ ЭКСПЕРИМЕНТА (можно менять перед первым запуском)
# ============================================================================
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("LIVER_DATA_DIR", PROJECT_DIR / "data" / "Task03_Liver"))
INDEX_DIR = Path(os.environ.get("LIVER_INDEX_DIR", PROJECT_DIR / "dataset_index"))
FOLDS_FILE = INDEX_DIR / "folds3.json"
EXPERIMENTS_DIR = Path(os.environ.get("LIVER_EXPERIMENTS_DIR", PROJECT_DIR / "experiments"))

EXPERIMENT_ID = os.environ.get("LIVER_EXPERIMENT_ID", "section5_report_v1")
ARCHITECTURE = "unetpp"

# Выбор моделей для текущего вызова. Не входит в контроль неизменности методики.
ENCODERS_TO_TRAIN = [
    value.strip() for value in os.environ.get(
        "LIVER_ENCODERS", "resnet50,densenet201,efficientnet_b4,convnextv2_nano"
    ).split(",") if value.strip()
]
FOLDS_TO_TRAIN = [
    int(value.strip()) for value in os.environ.get("LIVER_FOLDS", "1,2,3").split(",")
    if value.strip()
]

# Логика старого эксперимента; не менять при сравнении энкодеров.
PRETRAINED = True
IMAGE_SIZE = 512
HU_WINDOW = (-100.0, 200.0)
CONTEXT_SLICES = 3
MAX_EPOCHS = 150
BATCH_SIZE = 4
ACCUMULATION_STEPS = 2
VAL_BATCH_SIZE = 4
SAMPLES_PER_EPOCH = 8192
SAMPLING_PROPORTIONS = (0.20, 0.30, 0.50)   # без печени / печень / опухоль
LR_ENCODER = 1e-4
LR_DECODER = 3e-4
WEIGHT_DECAY = 1e-4
CE_CLASS_WEIGHTS = (0.5, 1.0, 3.0)
LOSS_WEIGHTS = (0.5, 0.25, 0.25)          # CE / Dice печени / Dice опухоли
EARLY_STOP_PATIENCE = 10
SCHEDULER_PATIENCE = 4
MIN_DICE_IMPROVEMENT = 0.001
SEED = 42
LOG_EVERY_BATCHES = 100

# Незавершенный запуск отправить в отдельную папку .failed_YYYY... и начать с нуля.
# Сами старые файлы не удаляются. Завершенные модели всегда пропускаются.
RESTART_INCOMPLETE = True
# ============================================================================


def build_config():
    # Защищаем сравнимость: если изменить код подготовки или обучения в середине
    # цикла моделей, управляющий потребует новый EXPERIMENT_ID.
    code_files = [
        *PROJECT_DIR.glob("*.py"),
        *(PROJECT_DIR / "core").glob("*.py"),
        PROJECT_DIR / "requirements.txt",
        PROJECT_DIR / "Dockerfile",
        PROJECT_DIR / "compose.yaml",
    ]
    code_files = sorted(path for path in code_files if path.is_file())
    code_hash = digest_json({p.relative_to(PROJECT_DIR).as_posix(): file_sha256(p) for p in code_files})
    index_file = INDEX_DIR / "slices_checkpoint.csv"
    if not index_file.exists():
        index_file = INDEX_DIR / "slices_index.xlsx"
    return {
        "code_sha256": code_hash,
        "index_sha256": file_sha256(index_file),
        "architecture": ARCHITECTURE, "data_dir": str(DATA_DIR.resolve()),
        "index_dir": str(INDEX_DIR.resolve()), "folds_file": str(FOLDS_FILE.resolve()),
        "pretrained": PRETRAINED, "image_size": IMAGE_SIZE,
        "hu_window": list(HU_WINDOW), "context_slices": CONTEXT_SLICES,
        "max_epochs": MAX_EPOCHS, "batch_size": BATCH_SIZE,
        "accumulation_steps": ACCUMULATION_STEPS, "val_batch_size": VAL_BATCH_SIZE,
        "samples_per_epoch": SAMPLES_PER_EPOCH,
        "sampling_proportions": list(SAMPLING_PROPORTIONS),
        "lr_encoder": LR_ENCODER, "lr_decoder": LR_DECODER,
        "weight_decay": WEIGHT_DECAY,
        "ce_class_weights": list(CE_CLASS_WEIGHTS), "loss_weights": list(LOSS_WEIGHTS),
        "early_stop_patience": EARLY_STOP_PATIENCE,
        "scheduler_patience": SCHEDULER_PATIENCE,
        "min_dice_improvement": MIN_DICE_IMPROVEMENT,
        "seed": SEED, "log_every_batches": LOG_EVERY_BATCHES,
        "encoder_timm_names": ENCODER_TIMM,  # запрещает незаметно менять источники pretrained
        "fold_sha256": file_sha256(FOLDS_FILE),
    }


def report_cv(exp_root, architecture):
    rows=[]
    for enc in ENCODERS_TO_TRAIN:
        for fold in FOLDS_TO_TRAIN:
            completed=model_run_dir(exp_root,architecture,enc,fold)/"completed.json"
            if completed.is_file():
                d=read_json(completed)
                rows.append({"encoder":enc,"fold":fold,"tumor_macro_dice":d["best_tumor_macro_dice"],
                             "best_epoch":d["best_epoch"],"epochs_run":d["epochs_run"],
                             "n_val_tumor_patients":d.get("n_val_tumor_patients",0)})
    report=exp_root/"cv_summary.csv"
    with report.open("w",encoding="utf-8-sig",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=["encoder","fold","tumor_macro_dice","best_epoch","epochs_run","n_val_tumor_patients"])
        wr.writeheader()
        wr.writerows(rows)
    expected = len(ENCODERS_TO_TRAIN) * len(FOLDS_TO_TRAIN)
    print(f"CV summary: {report}; завершено моделей: {len(rows)}/{expected}")
    # Каждый пациент с опухолью в CV участвует в валидации ровно один раз.
    # Поэтому правильное CV-макро -- взвешенное среднее трех fold-macro по числу таких пациентов.
    for enc in ENCODERS_TO_TRAIN:
        rs=[r for r in rows if r["encoder"]==enc]
        if set(r["fold"] for r in rs)=={1,2,3}:
            den=sum(r["n_val_tumor_patients"] for r in rs)
            if den:
                weighted=sum(r["tumor_macro_dice"]*r["n_val_tumor_patients"] for r in rs)/den
                print(f"  {enc}: 3-fold OOF macro Dice опухоли={weighted:.4f} (n={den})")


def main():
    if ARCHITECTURE != "unetpp":
        raise ValueError("Этот проект обучает только U-Net++")
    if not ENCODERS_TO_TRAIN or len(set(ENCODERS_TO_TRAIN))!=len(ENCODERS_TO_TRAIN):
        raise ValueError("Укажите непустой список уникальных энкодеров")
    if any(e not in ENCODER_TIMM for e in ENCODERS_TO_TRAIN):
        raise ValueError(f"Доступны {sorted(ENCODER_TIMM)}")
    if not FOLDS_TO_TRAIN or any(k not in (1,2,3) for k in FOLDS_TO_TRAIN) or len(set(FOLDS_TO_TRAIN))!=len(FOLDS_TO_TRAIN):
        raise ValueError("FOLDS_TO_TRAIN: уникальные ID 1,2,3")
    validate_folds(FOLDS_FILE)
    if not (INDEX_DIR/"slices_checkpoint.csv").exists() and not (INDEX_DIR/"slices_index.xlsx").exists():
        raise FileNotFoundError("Сначала python prepare_dataset.py --mode all")
    if CONTEXT_SLICES not in (1,3) or IMAGE_SIZE<=0 or HU_WINDOW[0]>=HU_WINDOW[1]:
        raise ValueError("Неверные настройки входа")
    if min(MAX_EPOCHS,BATCH_SIZE,ACCUMULATION_STEPS,VAL_BATCH_SIZE,SAMPLES_PER_EPOCH,LOG_EVERY_BATCHES)<=0:
        raise ValueError("Неверные параметры обучения")
    if len(SAMPLING_PROPORTIONS)!=3 or sum(SAMPLING_PROPORTIONS)<=0:
        raise ValueError("Неверная балансировка")
    exp_root=EXPERIMENTS_DIR / EXPERIMENT_ID
    exp_root.mkdir(parents=True,exist_ok=True)
    cfg=build_config()
    cfg_path=exp_root/"experiment_config.json"
    if cfg_path.is_file():
        old=read_json(cfg_path)
        if old!=cfg:
            changed=sorted(k for k in set(old)|set(cfg) if old.get(k)!=cfg.get(k))
            raise ValueError(f"Эксперимент {EXPERIMENT_ID} уже существует с другим набором настроек: {changed}. "
                             "Создайте новый EXPERIMENT_ID вместо смешивания экспериментов")
    else:
        write_json(cfg_path,cfg)
    print(f"Запуск {EXPERIMENT_ID}: {ARCHITECTURE}; фолды {FOLDS_TO_TRAIN}; энкодеры {ENCODERS_TO_TRAIN}",flush=True)
    try:
        for encoder in ENCODERS_TO_TRAIN:
            for fold in FOLDS_TO_TRAIN:
                run_dir=model_run_dir(exp_root,ARCHITECTURE,encoder,fold)
                completed=run_dir/"completed.json"
                if completed.is_file():
                    if not (run_dir/"best_model.pth").is_file():
                        raise RuntimeError(f"Найден completed.json без best_model.pth: {run_dir}")
                    print(f"SKIP completed: {encoder}, fold {fold}",flush=True)
                    continue
                if run_dir.exists() and any(run_dir.iterdir()):
                    if not RESTART_INCOMPLETE:
                        raise FileExistsError(f"Незавершенный запуск: {run_dir}")
                    stamp=datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                    archived=run_dir.with_name(run_dir.name+".failed_"+stamp)
                    run_dir.rename(archived)
                    print(f"ARCHIVED interrupted -> {archived}",flush=True)
                print(f"START {encoder} fold={fold}",flush=True)
                cmd=[sys.executable,str(PROJECT_DIR/"train_model.py"),"--config",str(cfg_path),
                     "--encoder",encoder,"--fold",str(fold)]
                subprocess.run(cmd,cwd=PROJECT_DIR,check=True)
                print(f"DONE {encoder} fold={fold}",flush=True)
    finally:
        report_cv(exp_root,ARCHITECTURE)

if __name__=="__main__":
    main()
