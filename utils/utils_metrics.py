"""Online semantic segmentation metrics (mIoU, mF1, OA, Kappa, mPA)."""

import numpy as np


def fast_hist(gt, pred, n):
    """Compute [n, n] confusion matrix (rows=GT, cols=Pred)."""
    valid = (gt >= 0) & (gt < n) & (pred >= 0) & (pred < n)
    return np.bincount(
        n * gt[valid].astype(int) + pred[valid].astype(int),
        minlength=n ** 2,
    ).reshape(n, n)


def per_class_iu(hist):
    """Per-class Intersection over Union: TP / (TP + FP + FN)."""
    return np.diag(hist) / np.maximum(hist.sum(1) + hist.sum(0) - np.diag(hist), 1)


def per_class_PA_Recall(hist):
    """Per-class Recall / Pixel Accuracy: TP / (TP + FN)."""
    return np.diag(hist) / np.maximum(hist.sum(1), 1)


def per_class_Precision(hist):
    """Per-class Precision: TP / (TP + FP)."""
    return np.diag(hist) / np.maximum(hist.sum(0), 1)


def per_Accuracy(hist):
    """Overall Accuracy: sum(TP) / total."""
    return np.sum(np.diag(hist)) / np.maximum(np.sum(hist), 1)


def calculate_kappa(hist):
    """Compute Overall Accuracy and Cohen's Kappa coefficient."""
    total = np.maximum(np.sum(hist), 1)
    observed = np.sum(np.diag(hist)) / total
    row = np.sum(hist, axis=1)
    col = np.sum(hist, axis=0)
    chance = np.sum(row * col) / (total ** 2)
    kappa = (observed - chance) / (1 - chance + 1e-12)
    return observed, kappa


class SegMetric:
    """Online confusion-matrix accumulator for semantic segmentation."""

    def __init__(self, num_classes: int, ignore_index: int = 255):
        self.n = int(num_classes)
        self.ignore_index = int(ignore_index)
        self.hist = np.zeros((self.n, self.n), dtype=np.float64)

    def reset(self):
        self.hist[:] = 0

    def add_batch(self, pred, gt):
        """Accumulate a batch of predicted and ground-truth masks [B, H, W] or [H, W]."""
        if hasattr(pred, "detach"):
            pred = pred.detach().cpu().numpy()
        if hasattr(gt, "detach"):
            gt = gt.detach().cpu().numpy()
        pred = np.asarray(pred).astype(np.int64).reshape(-1)
        gt = np.asarray(gt).astype(np.int64).reshape(-1)
        valid = gt != self.ignore_index
        self.hist += fast_hist(gt[valid], pred[valid], self.n)

    def evaluate(self, name_classes=None, verbose=False):
        """Summarize accumulated confusion matrix into percentage metrics."""
        ious = per_class_iu(self.hist)
        recall = per_class_PA_Recall(self.hist)
        precision = per_class_Precision(self.hist)
        f1 = (2 * recall * precision) / (precision + recall + 1e-12)
        oa, kappa = calculate_kappa(self.hist)

        res = {
            "mIoU": float(np.nanmean(ious) * 100),
            "mF1": float(np.nanmean(f1) * 100),
            "mPA": float(np.nanmean(recall) * 100),
            "OA": float(oa * 100),
            "Kappa": float(kappa * 100),
            "IoU_per_class": (ious * 100).tolist(),
            "F1_per_class": (f1 * 100).tolist(),
        }
        if verbose:
            cls_names = name_classes or [f"class_{i}" for i in range(self.n)]
            for i, nm in enumerate(cls_names):
                print(
                    f"===> {nm:20s}: IoU={ious[i] * 100:6.2f}  "
                    f"Recall={recall[i] * 100:6.2f}  Precision={precision[i] * 100:6.2f}  "
                    f"F1={f1[i] * 100:6.2f}"
                )
            print(
                f"===> mIoU={res['mIoU']:.2f}  mF1={res['mF1']:.2f}  "
                f"OA={res['OA']:.2f}  Kappa={res['Kappa']:.2f}  mPA={res['mPA']:.2f}"
            )
        return res
