"""PyTorch 数据集：加载预处理后的 ROI，支持 patch 采样与在线数据增强。"""

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from scipy import ndimage
from torch.utils.data import Dataset


def list_samples(proc_dir):
    """扫描预处理目录，返回 (image_path, label_path, case_id) 列表。"""
    samples = []
    for folder in sorted(p for p in Path(proc_dir).iterdir() if p.is_dir()):
        for suffix in (".nii.gz", ".nii"):
            img, lab = folder / ("image" + suffix), folder / ("label" + suffix)
            if img.is_file() and lab.is_file():
                samples.append((str(img), str(lab), folder.name))
                break
    return samples


def check_dataset(cfg):
    samples = list_samples(cfg.proc_dir)
    manifest = Path(cfg.proc_dir) / "dataset.json"
    if manifest.exists():
        meta = json.loads(manifest.read_text(encoding="utf-8"))
        if (
            cfg.mode != meta["mode"]
            or cfg.num_classes != meta["num_classes"]
            or sorted(meta["cases"]) != [s[2] for s in samples]
            or not np.allclose(cfg.target_spacing, meta["target_spacing"])
            or not np.allclose(cfg.clip_range, meta["clip_range"])
        ):
            raise ValueError("Cohort or configuration differs from dataset.json")
    elif cfg.mode == "full" or cfg.num_classes != 2:
        raise ValueError("Run preprocessing first; dataset.json is missing")
    if not samples:
        raise ValueError("No processed samples")
    return samples


def load_pair(img_path, lab_path, num_classes):
    ref, mask = nib.load(img_path), nib.load(lab_path)
    if (
        len(ref.shape) != 3
        or ref.shape != mask.shape
        or not np.allclose(ref.affine, mask.affine, rtol=0, atol=1e-4)
    ):
        raise ValueError(f"Misaligned image and mask: {img_path}")
    image = np.asanyarray(ref.dataobj).astype(np.float32, copy=False)
    lab = np.asanyarray(mask.dataobj)
    if lab.dtype == np.uint8:
        valid = lab.max() < num_classes and all(np.any(lab == c) for c in range(num_classes))
    else:
        valid = np.array_equal(np.unique(lab), np.arange(num_classes))
    if not valid:
        raise ValueError(f"{lab_path}: expected all labels 0..{num_classes - 1}")
    return image, lab.astype(np.uint8, copy=False), ref


def split_by_patient(samples, val_ratio, test_ratio, seed):
    """按患者（而非按切片/按侧）划分，防止同一患者数据泄漏到训练与测试中。"""
    patients = {}
    for s in samples:
        cid = s[2]
        # 真实数据为 "M000123_L"/"M000123_R"（同一患者左右侧必须同组）；
        # 无 _L/_R 后缀的样本（如合成数据）自身即为一个独立患者
        pid = cid.rsplit("_", 1)[0] if cid.endswith(("_L", "_R")) else cid
        patients.setdefault(pid, []).append(s)
    rng = np.random.RandomState(seed)
    pids = sorted(patients.keys())
    rng.shuffle(pids)
    n = len(pids)
    n_test = max(round(n * test_ratio), 1)
    n_val = max(round(n * val_ratio), 1)
    if not (0 < val_ratio < 1 and 0 < test_ratio < 1 and n_test + n_val < n):
        raise ValueError("Need non-empty train, validation and test sets of distinct patients")
    test_p = set(pids[:n_test])
    val_p = set(pids[n_test : n_test + n_val])
    train, val, test = [], [], []
    for pid, ss in patients.items():
        if pid in test_p:
            test.extend(ss)
        elif pid in val_p:
            val.extend(ss)
        else:
            train.extend(ss)
    return train, val, test


class TMJDataset(Dataset):
    """每个 __getitem__ 返回一个 patch：(1, D, H, W) 影像 与 (D, H, W) 标签。"""

    def __init__(
        self,
        samples,
        patch_size,
        pos_sample_prob=0.7,
        augment=False,
        cache=True,
        iters_per_epoch=1,
        num_classes=2,
    ):
        self.num_classes = num_classes
        self._foreground = {}
        self.samples = samples
        self.patch_size = tuple(patch_size)
        self.pos_prob = pos_sample_prob
        self.augment = augment
        self.cache = cache
        self.iters = iters_per_epoch  # 每例样本每轮被随机采 patch 的次数
        self._cache = {}

    def _load(self, i):
        i = i % len(self.samples)  # iters_per_epoch > 1 时循环复用样本
        if self.cache and i in self._cache:
            return self._cache[i]
        img_path, lab_path, _ = self.samples[i]
        img, lab, _ = load_pair(img_path, lab_path, self.num_classes)
        if self.cache:
            self._cache[i] = (img, lab)
            self._foreground[i] = np.argwhere(lab > 0).astype(np.int32)
        return img, lab

    def __len__(self):
        return len(self.samples) * self.iters

    # ---------------- patch 采样 ----------------
    def _sample_patch(self, img, lab, fg=None):
        ps = self.patch_size
        shape = img.shape
        if np.random.rand() < self.pos_prob:
            # 正样本过采样：随机选一个前景体素，以它为中心裁 patch
            if fg is None:
                fg = np.argwhere(lab > 0)
            center = fg[np.random.randint(len(fg))]
        else:
            center = [np.random.randint(s) for s in shape]
        lo = [int(np.clip(c - p // 2, 0, max(s - p, 0))) for c, p, s in zip(center, ps, shape)]
        sl = [slice(l, min(l + p, s)) for l, p, s in zip(lo, ps, shape)]
        img_p, lab_p = img[tuple(sl)], lab[tuple(sl)]
        # 边界不足时补零
        if img_p.shape != ps:
            pad = [(0, p - s) for p, s in zip(ps, img_p.shape)]
            img_p = np.pad(img_p, pad, constant_values=float(img_p.min()))
            lab_p = np.pad(lab_p, pad, constant_values=0)
        return img_p, lab_p

    # ---------------- 在线数据增强 ----------------
    def _augment(self, img, lab):
        # 1) 随机翻转（三个轴独立）
        for ax in range(3):
            if np.random.rand() < 0.5:
                img = np.flip(img, ax)
                lab = np.flip(lab, ax)
        # 2) 随机 90° 整数倍旋转（任选两个轴构成的平面）
        if np.random.rand() < 0.75:
            axes = tuple(np.random.choice(3, 2, replace=False))
            k = np.random.randint(0, 4)
            img = np.rot90(img, k, axes)
            lab = np.rot90(lab, k, axes)
        # 3) 小角度旋转（仅影像用线性插值，标签最近邻）
        if np.random.rand() < 0.5:
            angle = np.random.uniform(-15, 15)
            axes = tuple(np.random.choice(3, 2, replace=False))
            img = ndimage.rotate(img, angle, axes=axes, reshape=False, order=1, mode="nearest")
            lab = ndimage.rotate(lab, angle, axes=axes, reshape=False, order=0, mode="nearest")
        # 4) 强度扰动：亮度 / 对比度
        if np.random.rand() < 0.5:
            img = img * np.random.uniform(0.9, 1.1) + np.random.uniform(-0.1, 0.1)
        # 5) 高斯噪声
        if np.random.rand() < 0.3:
            img = img + np.random.normal(0, 0.05, img.shape).astype(np.float32)
        return np.ascontiguousarray(img), np.ascontiguousarray(lab)

    def __getitem__(self, i):
        img, lab = self._load(i)
        img_p, lab_p = self._sample_patch(img, lab, self._foreground.get(i % len(self.samples)))
        if self.augment:
            img_p, lab_p = self._augment(img_p, lab_p)
        img_t = torch.from_numpy(img_p[None].astype(np.float32))  # (1, D, H, W)
        lab_t = torch.from_numpy(lab_p.astype(np.int64))  # (D, H, W)
        return img_t, lab_t
