"""Interactively inspect ground-truth liver and tumor masks for one MSD series."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from matplotlib.widgets import Slider


PROJECT_DIR = Path(__file__).resolve().parent


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(os.environ.get("LIVER_DATA_DIR", PROJECT_DIR / "data" / "Task03_Liver")),
        help="путь к Task03_Liver с dataset.json",
    )
    parser.add_argument("--patient-id", help="ID серии, например liver_32; если не задан, будет запрос")
    parser.add_argument("--hu-min", type=float, default=-100.0, help="нижняя граница окна КТ")
    parser.add_argument("--hu-max", type=float, default=200.0, help="верхняя граница окна КТ")
    return parser


def load_series(data_dir: Path, patient_id: str):
    dataset_file = data_dir / "dataset.json"
    if not dataset_file.is_file():
        raise FileNotFoundError(f"Не найден файл датасета: {dataset_file}")

    dataset = json.loads(dataset_file.read_text(encoding="utf-8"))
    series = {}
    for item in dataset.get("training", []):
        image_path = data_dir / item["image"].removeprefix("./")
        mask_path = data_dir / item["label"].removeprefix("./")
        series_id = image_path.name.removesuffix(".nii.gz").removesuffix(".nii")
        if series_id in series:
            raise ValueError(f"Повторный ID серии в dataset.json: {series_id}")
        series[series_id] = (image_path, mask_path)

    if patient_id not in series:
        available = ", ".join(sorted(series))
        raise ValueError(f"Серия {patient_id!r} не найдена. Доступные ID: {available}")

    image_path, mask_path = series[patient_id]
    if not image_path.is_file() or not mask_path.is_file():
        raise FileNotFoundError(f"Не найдена КТ или маска: {image_path}; {mask_path}")
    ct = nib.load(str(image_path))
    seg = nib.load(str(mask_path))
    if ct.ndim != 3 or seg.ndim != 3 or ct.shape != seg.shape:
        raise ValueError(f"Размеры КТ и маски не совпадают: {ct.shape} != {seg.shape}")
    if not np.allclose(ct.affine, seg.affine, atol=1e-3):
        raise ValueError("Координатные преобразования КТ и маски не совпадают")

    ct = nib.as_closest_canonical(ct)
    seg = nib.as_closest_canonical(seg)
    if ct.shape != seg.shape or not np.allclose(ct.affine, seg.affine, atol=1e-3):
        raise ValueError("Не удалось согласовать ориентацию КТ и маски")
    return ct, seg


def make_overlay(mask: np.ndarray) -> np.ndarray:
    overlay = np.zeros((*mask.shape, 4), dtype=np.float32)
    overlay[mask == 1] = (0.10, 0.90, 0.25, 0.48)
    overlay[mask == 2] = (1.00, 0.16, 0.18, 0.72)
    return overlay


def show_series(patient_id: str, ct, seg, hu_min: float, hu_max: float) -> None:
    depth = ct.shape[2]
    figure, axis = plt.subplots(figsize=(9, 8))
    figure.subplots_adjust(bottom=0.16, top=0.90)

    def read_slice(z: int):
        image = np.asarray(ct.dataobj[:, :, z], dtype=np.float32)
        mask = np.asarray(seg.dataobj[:, :, z], dtype=np.uint8)
        if not np.isin(np.unique(mask), (0, 1, 2)).all():
            raise ValueError(f"Неожиданные классы маски в {patient_id}, slice {z}: {np.unique(mask)}")
        image = np.rot90(np.clip(image, hu_min, hu_max))
        mask = np.rot90(mask)
        return image, mask

    image, mask = read_slice(0)
    image_artist = axis.imshow(image, cmap="gray", vmin=hu_min, vmax=hu_max)
    mask_artist = axis.imshow(make_overlay(mask), interpolation="nearest")
    axis.axis("off")

    slider_axis = figure.add_axes((0.16, 0.07, 0.70, 0.035))
    slider = Slider(slider_axis, "Срез", 0, depth - 1, valinit=0, valstep=1)

    def update(value):
        z = int(value)
        image, mask = read_slice(z)
        image_artist.set_data(image)
        mask_artist.set_data(make_overlay(mask))
        axis.set_title(
            f"{patient_id} — срез {z + 1}/{depth} "
            f"(печень: {int((mask == 1).sum()):,} px; опухоль: {int((mask == 2).sum()):,} px)"
        )
        figure.canvas.draw_idle()

    def on_key(event):
        if event.key in ("right", "up"):
            slider.set_val(min(depth - 1, int(slider.val) + 1))
        elif event.key in ("left", "down"):
            slider.set_val(max(0, int(slider.val) - 1))

    slider.on_changed(update)
    figure.canvas.mpl_connect("key_press_event", on_key)
    update(0)
    figure.suptitle("КТ и исходная разметка  |  печень  |  опухоль", fontsize=12)
    plt.show()


def main() -> None:
    args = get_parser().parse_args()
    if args.hu_min >= args.hu_max:
        raise ValueError("--hu-min должен быть меньше --hu-max")

    patient_id = args.patient_id or input("Введите ID серии (например, liver_32): ").strip()
    if not patient_id:
        raise ValueError("ID серии не может быть пустым")
    ct, seg = load_series(args.data_dir, patient_id)
    show_series(patient_id, ct, seg, args.hu_min, args.hu_max)


if __name__ == "__main__":
    main()
