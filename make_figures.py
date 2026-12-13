
# -*- coding: utf-8 -*-
"""Графики 2–4 отчёта из тестовых CSV и статистики пациентов.
Рисунки сохраняются в LIVER_FIGURES_DIR (PNG 300 dpi и PDF).
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = Path(os.environ.get("LIVER_RESULTS_DIR", PROJECT_DIR / "ensemble" / "results"))
INDEX_DIR = Path(os.environ.get("LIVER_INDEX_DIR", PROJECT_DIR / "dataset_index"))
STATS_DIR = Path(os.environ.get("LIVER_STATS_DIR", INDEX_DIR))
OUT_DIR = Path(os.environ.get("LIVER_FIGURES_DIR", RESULTS_DIR / "figures"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
ENCODERS = ["resnet50", "densenet201", "efficientnet_b4", "convnextv2_nano"]
NAMES = {"resnet50": "ResNet50", "densenet201": "DenseNet201",
         "efficientnet_b4": "EfficientNet-B4", "convnextv2_nano": "ConvNeXtV2 Nano"}
B, SEED = 20000, 42
THRESHOLD = 0.70

sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
plt.rcParams.update({"figure.dpi": 120, "savefig.bbox": "tight", "axes.titleweight": "bold"})
PALETTE = dict(zip(ENCODERS, sns.color_palette("colorblind", 4)))


def read(name, **kw):
    directory = STATS_DIR if name == "dataset_patient_stats.csv" else RESULTS_DIR
    path = directory / name
    if not path.is_file():
        raise FileNotFoundError(f"Не найден обязательный CSV: {path}")
    return pd.read_csv(path, encoding="utf-8-sig", **kw)


def save(fig, name):
    fig.savefig(OUT_DIR / f"{name}.png", dpi=300)
    fig.savefig(OUT_DIR / f"{name}.pdf")
    plt.close(fig)


def boot_idx(n):
    return np.random.RandomState(SEED).randint(0, n, (B, n))


def mean_ci(x, idx):
    m = x[idx].mean(1)
    return x.mean(), *np.percentile(m, [2.5, 97.5])


# ---------- загрузка ----------
ens12 = read("12_models_patients.csv").set_index("patient_id")
ids = ens12.index.tolist()
tmask = (ens12.tumor_present == 1).values
singles = {(e, f): read(f"test_12_models_{e}_fold_{f}_patients.csv").set_index("patient_id").loc[ids]
           for e in ENCODERS for f in (1, 2, 3)}
ens4 = read("4_models_fold1_patients.csv").set_index("patient_id").loc[ids]
ens3 = {e: read(f"3_{e}_patients.csv").set_index("patient_id").loc[ids] for e in ENCODERS}
stats = read("dataset_patient_stats.csv").set_index("patient_id")

T = lambda df: df.tumor_dice.values[tmask]
idx = boot_idx(int(tmask.sum()))
mean_single = np.mean([T(v) for v in singles.values()], axis=0)

# ---------- Рис. 2: Dice опухоли, одиночные модели и ансамбли ----------
rows = []
for (e, f), v in singles.items():
    rows.append((f"{NAMES[e]}, фолд {f}", e, "Одиночная модель", *mean_ci(T(v), idx)))
rows.append(("Среднее по 12 одиночным", None, "Ансамбли", *mean_ci(mean_single, idx)))
for e in ENCODERS:
    rows.append((f"3 модели, {NAMES[e]}", e, "Ансамбли", *mean_ci(T(ens3[e]), idx)))
rows.append(("4 энкодера, фолд 1", None, "Ансамбли", *mean_ci(T(ens4), idx)))
rows.append(("12 моделей", None, "Ансамбли", *mean_ci(T(ens12), idx)))
d = pd.DataFrame(rows, columns=["name", "enc", "group", "mean", "lo", "hi"])
d.to_csv(OUT_DIR / "figure2_data.csv", index=False, encoding="utf-8-sig")

fig, ax = plt.subplots(figsize=(8, 7))
y = np.arange(len(d))[::-1]
colors = ["black" if pd.isna(e) else PALETTE[e] for e in d.enc]
ax.hlines(y, d.lo, d.hi, color="gray", lw=1.5, zorder=1)
ax.scatter(d["mean"], y, c=colors, s=45, zorder=2)
ax.set_yticks(y); ax.set_yticklabels(d.name)
ax.axvline(THRESHOLD, color="firebrick", ls="--", lw=1)
ax.text(THRESHOLD + 0.004, y[0], "порог 0,70", color="firebrick", va="center", fontsize=9)
ax.axhline(y[11] - 0.5, color="lightgray", lw=1)
ax.set_xlabel("Dice опухоли (среднее по 18 пациентам, 95% ДИ)")
ax.set_title("Одиночные модели и ансамбли")
save(fig, "figure2_models_ensembles")

# ---------- Рис. 4: Dice опухоли и её объём ----------
tq = ens12[tmask].join(stats[["tumor_ml"]])
tq["mean_single"] = mean_single
fig, ax = plt.subplots(figsize=(7.5, 5))
for _, r in tq.iterrows():
    ax.plot([r.tumor_ml] * 2, [r.mean_single, r.tumor_dice], color="lightgray", lw=1, zorder=1)
ax.scatter(tq.tumor_ml, tq.mean_single, color="gray", s=40, label="Среднее по 12 одиночным", zorder=2)
ax.scatter(tq.tumor_ml, tq.tumor_dice, color="firebrick", s=45, label="Ансамбль из 12 моделей", zorder=3)
ax.set_xscale("log"); ax.set_ylim(0, 1)
ax.set_xlabel("Объём опухоли по разметке, мл"); ax.set_ylabel("Dice опухоли пациента")
ax.set_title("Dice и объём опухоли (тест, 18 пациентов)"); ax.legend(frameon=True)
save(fig, "figure4_dice_vs_volume")

# ---------- Рис. 3: распределение Dice по пациентам ----------
long = pd.concat([
    pd.DataFrame({"Вариант": "Одиночные\n(среднее 12)", "Dice": mean_single}),
    pd.DataFrame({"Вариант": "4 энкодера,\nфолд 1", "Dice": T(ens4)}),
    pd.DataFrame({"Вариант": "12 моделей", "Dice": T(ens12)}),
])
fig, ax = plt.subplots(figsize=(6, 5))
sns.boxplot(data=long, x="Вариант", y="Dice", color="white", fliersize=0, width=0.5, ax=ax)
sns.stripplot(data=long, x="Вариант", y="Dice", color=".25", size=5, jitter=0.12, ax=ax)
ax.set_ylim(0, 1); ax.set_xlabel(""); ax.set_ylabel("Dice опухоли пациента")
ax.set_title("Распределение Dice по пациентам")
save(fig, "figure3_per_patient")
print("Готово:", OUT_DIR.resolve())
