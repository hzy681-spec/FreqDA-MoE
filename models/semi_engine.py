"""Semi-supervised training utilities for FreqDA-MoE (EMA teacher, PAP, losses)."""

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class EMATeacher:
    """Exponential moving average teacher."""

    def __init__(self, student: nn.Module, alpha: float = 0.999):
        self.alpha = alpha
        self.model = copy.deepcopy(student)
        for p in self.model.parameters():
            p.requires_grad = False
        self.model.eval()

    @torch.no_grad()
    def update(self, student: nn.Module, step: int):
        alpha = min(1 - 1 / (step + 1), self.alpha)
        for pt, ps in zip(self.model.parameters(), student.parameters()):
            pt.data.mul_(alpha).add_(ps.data, alpha=1 - alpha)
        for bt, bs in zip(self.model.buffers(), student.buffers()):
            bt.data.copy_(bs.data)

    @torch.no_grad()
    def predict(self, img, **kwargs):
        self.model.eval()
        return self.model(img, **kwargs)


@torch.no_grad()
def phase_anchored_pseudo(teacher: EMATeacher, apd, x_w: torch.Tensor,
                          num_probe: int = 2, conf_thresh: float = 0.95):
    """Generate pseudo-labels weighted by confidence and cross-probe phase agreement.

    The teacher predicts on the weak unlabeled view and on M independent
    phase-preserving APD probes. Each pixel weight is 1[c >= tau] * c * rho.
    """
    logits_w = teacher.predict(x_w)['logits']
    prob_w = logits_w.softmax(dim=1)
    conf, pseudo = prob_w.max(dim=1)

    agree = torch.zeros_like(conf)
    probes = max(1, int(num_probe))
    for _ in range(probes):
        x_apd = apd.synthesize(x_w)
        logits_a = teacher.predict(x_apd)['logits']
        pred_a = logits_a.argmax(dim=1)
        agree += (pred_a == pseudo).float()
    rho = agree / float(probes)

    keep = (conf >= conf_thresh).float()
    weight = keep * conf * rho
    return pseudo, weight, rho, conf


def dice_loss(logits, target, num_classes, ignore_index=255, eps=1e-6):
    """Multi-class soft Dice loss."""
    prob = logits.softmax(dim=1)
    valid = target != ignore_index
    safe_target = target.clone()
    safe_target[~valid] = 0
    onehot = F.one_hot(safe_target, num_classes).permute(0, 3, 1, 2).float()
    onehot = onehot * valid.unsqueeze(1)
    prob = prob * valid.unsqueeze(1)
    dims = (0, 2, 3)
    inter = (prob * onehot).sum(dims)
    card = prob.sum(dims) + onehot.sum(dims)
    dice = (2 * inter + eps) / (card + eps)
    return 1 - dice.mean()


def supervised_loss(logits, target, num_classes, ignore_index=255):
    """Supervised CE + Dice loss."""
    ce = F.cross_entropy(logits, target, ignore_index=ignore_index)
    dc = dice_loss(logits, target, num_classes, ignore_index)
    return ce + dc, ce.detach(), dc.detach()


def weighted_consistency_loss(logits_s, pseudo, weight, ignore_mask=None):
    """Confidence- and phase-stability-weighted consistency loss."""
    ce_map = F.cross_entropy(logits_s, pseudo, reduction='none')
    w = weight
    if ignore_mask is not None:
        w = w * (ignore_mask != 255).float()
    return (ce_map * w).sum() / (w.sum() + 1e-6)


def cosine_rampup(step, total, up_ratio=0.2, peak=1.0):
    """Cosine ramp-up schedule for unlabeled consistency weights."""
    up = max(1, int(total * up_ratio))
    if step >= up:
        return peak
    x = step / up
    return peak * 0.5 * (1 - math.cos(math.pi * x))


if __name__ == '__main__':
    import os
    import sys

    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from models.freqda_model import FreqDAMoE
    from models.freq_disentangle import AmplitudePhaseDecouple

    torch.manual_seed(0)
    num_classes = 6
    student = FreqDAMoE(num_classes=num_classes, img_size=256, sam_checkpoint=None)
    teacher = EMATeacher(student, alpha=0.99)
    apd = AmplitudePhaseDecouple(radius_ratio=0.1, beta=0.5)

    x_l = torch.randn(1, 3, 256, 256)
    y_l = torch.randint(0, num_classes, (1, 256, 256))
    x_uw = torch.randn(1, 3, 256, 256)
    x_us = torch.randn(1, 3, 256, 256)

    apd.update_bank(x_l)
    out_l = student(x_l)
    l_sup, ce, dc = supervised_loss(out_l['logits'], y_l, num_classes)
    pseudo, weight, rho, conf = phase_anchored_pseudo(
        teacher, apd, x_uw, num_probe=2, conf_thresh=0.0
    )
    out_s = student(x_us)
    out_a = student(apd.synthesize(x_uw))
    l_fix = weighted_consistency_loss(out_s['logits'], pseudo, weight)
    l_apd = weighted_consistency_loss(out_a['logits'], pseudo, weight)
    teacher.update(student, step=1)
    print(f'L_sup={float(l_sup):.4f} L_fix={float(l_fix):.4f} L_apd={float(l_apd):.4f} '
          f'rho={float(rho.mean()):.4f} ramp={cosine_rampup(100, 1000):.4f}')
