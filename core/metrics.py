"""Макро и микро метрики по пациентам; воспроизводят исходную валидацию."""
from collections import defaultdict
import numpy as np
import torch


def confusion_metrics(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    dice = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return {"dice": dice, "precision": precision, "recall": recall}


class MetricsCollector:
    def __init__(self, ids):
        self.ids = list(ids)
        self.stats = {pid: {
            "liver": [0, 0, 0], "tumor": [0, 0, 0], "tumor_gt": 0,
            "tumor_fp_slices": 0, "no_tumor_slices": 0,
            "category_fp_pixels": [0, 0, 0], "category_n_slices": [0, 0, 0],
        } for pid in ids}

    @torch.no_grad()
    def update(self, pred, target, pids):
        # pred/target: [B, H, W] bool/int on same device.
        lp, lg = pred > 0, target > 0
        tp, tg = pred == 2, target == 2
        axes = (1, 2)
        liver_tp = (lp & lg).sum(axes)
        liver_fp = (lp & ~lg).sum(axes)
        liver_fn = (~lp & lg).sum(axes)
        tumor_tp = (tp & tg).sum(axes)
        tumor_fp = (tp & ~tg).sum(axes)
        tumor_fn = (~tp & tg).sum(axes)
        tumor_gt = tg.sum(axes)
        # категории определяются по GT, а не по предсказанию
        cats = torch.where(tumor_gt > 0, 2, torch.where(lg.any(dim=axes), 1, 0))
        values = torch.stack((liver_tp, liver_fp, liver_fn, tumor_tp, tumor_fp, tumor_fn,
                              tumor_gt, (tp.sum(axes) > 0).long(), cats), dim=1).cpu().tolist()
        for pid, (a,b,c,d,e,f,gt_count,positive_pred,cat) in zip(pids, values):
            s = self.stats[pid]
            for i, v in enumerate((a,b,c)):
                s["liver"][i] += int(v)
            for i, v in enumerate((d,e,f)):
                s["tumor"][i] += int(v)
            s["tumor_gt"] += int(gt_count)
            if not gt_count:
                s["no_tumor_slices"] += 1
                s["tumor_fp_slices"] += int(positive_pred)
            s["category_fp_pixels"][cat] += int(e)
            s["category_n_slices"][cat] += 1

    def patient_rows(self):
        rows = []
        for pid in self.ids:
            s = self.stats[pid]
            lv = confusion_metrics(*s["liver"])
            tm = confusion_metrics(*s["tumor"])
            rows.append({"patient_id": pid, "tumor_present": int(s["tumor_gt"] > 0),
                         **{f"liver_{k}": v for k, v in lv.items()},
                         **{f"tumor_{k}": v for k, v in tm.items()},
                         "liver_tp": s["liver"][0], "liver_fp": s["liver"][1], "liver_fn": s["liver"][2],
                         "tumor_tp": s["tumor"][0], "tumor_fp": s["tumor"][1], "tumor_fn": s["tumor"][2],
                         "fp_no_tumor_slices": s["tumor_fp_slices"],
                         "n_no_tumor_slices": s["no_tumor_slices"]})
        return rows

    def summary(self):
        rows = self.patient_rows()
        tumor_rows = [r for r in rows if r["tumor_present"]]
        def avg(data, key):
            return float(np.mean([r[key] for r in data])) if data else 0.
        lv_total = np.sum([self.stats[p]["liver"] for p in self.ids], axis=0)
        tm_total = np.sum([self.stats[p]["tumor"] for p in self.ids], axis=0)
        non_tumor_slices = sum(self.stats[p]["no_tumor_slices"] for p in self.ids)
        false_tumor_slices = sum(self.stats[p]["tumor_fp_slices"] for p in self.ids)
        stats = {
            "liver_macro_dice": avg(rows, "liver_dice"),
            "liver_macro_precision": avg(rows, "liver_precision"),
            "liver_macro_recall": avg(rows, "liver_recall"),
            "tumor_macro_dice": avg(tumor_rows, "tumor_dice"),
            "tumor_macro_precision": avg(tumor_rows, "tumor_precision"),
            "tumor_macro_recall": avg(tumor_rows, "tumor_recall"),
            "liver_micro_dice": confusion_metrics(*lv_total)["dice"],
            "tumor_micro_dice": confusion_metrics(*tm_total)["dice"],
            "n_tumor_patients": len(tumor_rows),
            "fp_patients_without_tumor": sum(int(r["tumor_fp"] > 0) for r in rows if not r["tumor_present"]),
            "fp_no_tumor_slices_pct": 100 * false_tumor_slices / max(1, non_tumor_slices),
        }
        for cat, name in enumerate(("no_liver", "liver_no_tumor", "tumor_gt")):
            pixels = sum(self.stats[p]["category_fp_pixels"][cat] for p in self.ids)
            count = sum(self.stats[p]["category_n_slices"][cat] for p in self.ids)
            stats[f"tumor_fp_pixels_per_{name}_slice"] = pixels / max(1, count)
        return stats


def remove_tumor_without_parenchyma(pred, min_parenchyma_pixels=1):
    """2D: если не видно класса 1, класс 2 превращается в 0.

    Важно: паренхима -- именно класс 1, а не объединение (1+2).
    Операция применяется к итоговой маске после soft-voting.
    """
    out = pred.clone()
    if out.ndim == 2:
        out = out.unsqueeze(0)
        squeeze = True
    else:
        squeeze = False
    counts = (out == 1).sum(dim=(1, 2))
    suppress = counts < min_parenchyma_pixels
    mask = suppress[:, None, None] & (out == 2)
    out[mask] = 0
    return out.squeeze(0) if squeeze else out
