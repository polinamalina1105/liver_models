"""Исходная CE + 2 soft Dice с раздельными масками печени и опухоли."""
import torch
from torch.nn import functional as F


def compute_loss(logits, target, ce_weights, loss_weights=(0.5, 0.25, 0.25)):
    ce = F.cross_entropy(logits.float(), target, weight=ce_weights)
    probs = torch.softmax(logits.float(), dim=1)
    liver_prob = probs[:, 1] + probs[:, 2]
    tumor_prob = probs[:, 2]
    liver_gt = (target != 0).float()
    tumor_gt = (target == 2).float()

    def soft_dice(pred, gt):
        intersection = (pred * gt).sum(dim=(0, 1, 2))
        denom = pred.sum(dim=(0, 1, 2)) + gt.sum(dim=(0, 1, 2))
        return 1.0 - (2 * intersection + 1) / (denom + 1)

    dl, dt = soft_dice(liver_prob, liver_gt), soft_dice(tumor_prob, tumor_gt)
    return (loss_weights[0] * ce + loss_weights[1] * dl + loss_weights[2] * dt,
            (ce.detach(), dl.detach(), dt.detach()))
