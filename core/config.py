"""Общие значения и безопасная загрузка конфигураций эксперимента."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

# Проверенные имена pretrained-весов из timm. Замена версии/весов = новый эксперимент.
ENCODERS = {
    "resnet50": "resnet50.a1_in1k",
    "densenet201": "densenet201.tv_in1k",
    "efficientnet_b4": "efficientnet_b4.ra2_in1k",
    "convnextv2_nano": "convnextv2_nano.fcmae_ft_in22k_in1k",
}
DECODER_CHANNELS = (16, 24, 48, 80, 128, 192)
NORMALIZE_MEAN = (0.485, 0.456, 0.406)
NORMALIZE_STD = (0.229, 0.224, 0.225)


def digest_json(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def validate_folds(folds_json):
    obj = read_json(folds_json)
    folds = obj.get("folds", [])
    test = obj.get("test", [])
    if len(folds) != 3 or len(test) != 20 or any(len(f) != 37 for f in folds):
        raise ValueError("В folds3.json ожидались 3 группы по 37 пациентов + Test=20")
    ids = [pid for f in folds for pid in f] + test
    if len(ids) != 131 or len(set(ids)) != 131:
        raise ValueError("В folds3.json повторяются ID или неполный набор")
    return obj


def fold_lists(folds_json, fold_id):
    obj = validate_folds(folds_json)
    if fold_id not in (1, 2, 3):
        raise ValueError("Номер фолда должен быть 1, 2 или 3")
    val = sorted(obj["folds"][fold_id - 1])
    train = sorted(p for n, fold in enumerate(obj["folds"], 1) if n != fold_id for p in fold)
    test = sorted(obj["test"])
    return train, val, test, digest_json({"train": train, "val": val, "test": test})


def experiment_root(project_dir, experiment_id):
    return Path(project_dir) / "experiments" / experiment_id


def model_run_dir(exp_root, architecture, encoder, fold):
    return Path(exp_root) / architecture / encoder / f"fold_{fold}"
