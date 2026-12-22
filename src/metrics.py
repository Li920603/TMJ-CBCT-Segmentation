"""评估指标：Dice / IoU / HD95 / ASD（表面距离基于体素中心的双向最近邻）。"""

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree


def dice_coefficient(pred, gt, label=1):
    p, g = pred == label, gt == label
    denom = p.sum() + g.sum()
    if denom == 0:
        return 1.0
    return 2.0 * (p & g).sum() / denom


def iou_score(pred, gt, label=1):
    p, g = pred == label, gt == label
    union = (p | g).sum()
    if union == 0:
        return 1.0
    return (p & g).sum() / union


def _surface_points(mask):
    """提取表面体素：mask 与其腐蚀结果的差集。"""
    eroded = ndimage.binary_erosion(mask, border_value=0)
    return mask & ~eroded


def surface_distances(pred, gt, spacing=(1.0, 1.0, 1.0)):
    """返回 pred 表面到 gt 表面的所有最近距离（mm），对称双向。"""
    if pred.sum() == 0 or gt.sum() == 0:
        return None
    # Index surface points only. Two full-volume float64 distance fields can
    # exceed host memory on a bilateral CBCT scan.
    p = np.argwhere(_surface_points(pred)) * spacing
    g = np.argwhere(_surface_points(gt)) * spacing
    return np.concatenate([cKDTree(g).query(p)[0], cKDTree(p).query(g)[0]])


def hausdorff95(pred, gt, label=1, spacing=(1.0, 1.0, 1.0)):
    d = surface_distances(pred == label, gt == label, spacing)
    if d is None:
        return np.nan
    return float(np.percentile(d, 95))


def asd_score(pred, gt, label=1, spacing=(1.0, 1.0, 1.0)):
    d = surface_distances(pred == label, gt == label, spacing)
    if d is None:
        return np.nan
    return float(d.mean())


def evaluate_case(pred, gt, spacing=(1.0, 1.0, 1.0), labels=(1,)):
    """单例评估，返回 {class: {dice, iou, hd95, asd}} 字典。"""
    result = {}
    for c in labels:
        distances = surface_distances(pred == c, gt == c, spacing)
        result[c] = {
            "dice": float(dice_coefficient(pred, gt, c)),
            "iou": float(iou_score(pred, gt, c)),
            "hd95": float(np.percentile(distances, 95)) if distances is not None else np.nan,
            "asd": float(distances.mean()) if distances is not None else np.nan,
        }
    return result
