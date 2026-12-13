
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

INDEX = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("dataset_index")
OUTPUT_DIR = Path(sys.argv[2]) if len(sys.argv) > 2 else INDEX
df = pd.read_csv(INDEX / "slices_checkpoint.csv", encoding="utf-8-sig")
folds = json.loads((INDEX / "folds3.json").read_text(encoding="utf-8-sig"))
group_of = {}
for k, f in enumerate(folds["folds"], 1):
    for p in f: group_of[p] = f"fold{k}"
for p in folds["test"]: group_of[p] = "test"

df["voxel_ml"] = df.spacing_x_mm * df.spacing_y_mm * df.spacing_z_mm / 1000.0
pat = df.groupby("patient_id").agg(
    slices=("slice_z", "count"),
    sx=("spacing_x_mm", "first"), sy=("spacing_y_mm", "first"), sz=("spacing_z_mm", "first"),
    liver_ml=("liver_total_px", lambda s: 0), tumor_px=("tumor_px", "sum"), liver_px=("liver_total_px", "sum"),
    s_tumor=("tumor_px", lambda s: int((s > 0).sum())), s_liver=("liver_total_px", lambda s: int((s > 0).sum())),
).reset_index()
vox = df.groupby("patient_id").voxel_ml.first()
pat["voxel_ml"] = pat.patient_id.map(vox)
pat["tumor_ml"] = pat.tumor_px * pat.voxel_ml
pat["liver_ml"] = pat.liver_px * pat.voxel_ml
pat["tumor_pct_liver"] = np.where(pat.liver_px > 0, 100 * pat.tumor_px / pat.liver_px, 0)
pat["group"] = pat.patient_id.map(group_of)

def q(s): 
    return f"медиана {s.median():.2f}; Q1–Q3 {s.quantile(.25):.2f}–{s.quantile(.75):.2f}; min–max {s.min():.2f}–{s.max():.2f}"

out = []
out.append(f"Пациентов: {len(pat)}; срезов всего: {len(df)}")
out.append("Срезов на пациента: " + q(pat.slices))
out.append("Размер пикселя x, мм: " + q(pat.sx))
out.append("Размер пикселя y, мм: " + q(pat.sy))
out.append("Толщина среза z, мм: " + q(pat.sz))
out.append("Размеры среза (px): " + ", ".join(f"{a}x{b}" for a, b in df[["width_px", "height_px"]].drop_duplicates().values))
out.append("\nКатегории срезов (всего / доля):")
cat = df.category.value_counts()
for c, n in cat.items(): out.append(f"  {c}: {n} ({100*n/len(df):.1f}%)")
out.append("\nПациенты без опухоли: " + str(int((pat.tumor_px == 0).sum())) + " из " + str(len(pat)))
pos = pat[pat.tumor_px > 0]
out.append("Объём опухоли у пациентов с опухолью, мл: " + q(pos.tumor_ml))
out.append("Объём печени, мл: " + q(pat.liver_ml))
out.append("Доля опухоли в объёме печени, %: " + q(pos.tumor_pct_liver))
out.append("Срезов с опухолью на пациента (только с опухолью): " + q(pos.s_tumor))
out.append("\nПо выборкам (пациентов / без опухоли / срезов с опухолью / медиана объёма опухоли, мл):")
for g, d in pat.groupby("group"):
    dp = d[d.tumor_px > 0]
    out.append(f"  {g}: {len(d)} / {int((d.tumor_px==0).sum())} / {int(d.s_tumor.sum())} / {dp.tumor_ml.median():.1f}")
text = "\n".join(out)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
(OUTPUT_DIR / "dataset_stats.txt").write_text(text, encoding="utf-8")
pat.drop(columns=["liver_ml"]).to_csv(
    OUTPUT_DIR / "dataset_patient_stats.csv", index=False, encoding="utf-8-sig"
)
print(text)
