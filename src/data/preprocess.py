"""Project 03: shared image-only preprocessing and aligned supervised targets."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to, resample_to_output

from src.config import CFG


def check_volume(nii):
    if len(nii.shape) != 3 or nii.header.get_xyzt_units()[0] not in ("mm", "unknown"):
        raise ValueError("Expected a 3D volume in millimetres")
    if not np.isfinite(nii.affine).all() or np.linalg.matrix_rank(nii.affine) != 4:
        raise ValueError("Invalid spatial affine")


def resample_nifti(nii, new_spacing, is_label):
    """Axis-aligned RAS grid covering the source voxel centres."""
    check_volume(nii)
    src = nib.Nifti1Image(nii.get_fdata(dtype=np.float32), nii.affine)
    return resample_to_output(
        src,
        voxel_sizes=new_spacing,
        order=0 if is_label else 1,
        cval=0 if is_label else float(src.dataobj.min()),
    )


def normalize_intensity(img, clip_range):
    if not np.isfinite(img).all():
        raise ValueError("Non-finite CBCT intensity")
    img = np.clip(img, *clip_range).astype(np.float32, copy=False)
    std = img.std()
    return (img - img.mean()) / (std if std > 1e-6 else 1.0)


def prepare_image(nii, cfg):
    """No mask, coordinates or patient metadata are needed at prediction time."""
    grid = resample_nifti(nii, cfg.target_spacing, is_label=False)
    image = normalize_intensity(np.asarray(grid.dataobj), cfg.clip_range)
    return nib.Nifti1Image(image, grid.affine)


def aligned_label(path, grid, num_classes):
    """Never interpret a side suffix as an anatomical class."""
    src = nib.load(path)
    check_volume(src)
    raw = np.asarray(src.dataobj)
    if not np.isfinite(raw).all() or raw.min() < 0 or not np.equal(raw, np.floor(raw)).all():
        raise ValueError(f"{path}: expected non-negative integer labels")
    if num_classes == 2:
        data = (raw > 0).astype(np.uint8)
    elif num_classes == 3 and np.array_equal(np.unique(raw), [0, 1, 2]):
        data = raw.astype(np.uint8)
    else:
        raise ValueError(f"{path}: three classes require 0=background, 1=condyle, 2=fossa")
    # A size match alone cannot establish spatial correspondence.
    transform = np.linalg.inv(grid.affine) @ src.affine
    points = np.argwhere(data)
    if not len(points):
        raise ValueError(f"{path}: empty mask")
    mapped = nib.affines.apply_affine(transform, points)
    if np.any(mapped < -0.5) or np.any(mapped >= np.array(grid.shape) - 0.5):
        raise ValueError(f"{path}: foreground outside image; check DICOM and NIfTI geometry")
    mask = resample_from_to(nib.Nifti1Image(data, src.affine), grid, order=0, mode="grid-constant")
    result = np.asarray(mask.dataobj)
    if any(not np.any(result == c) for c in range(1, num_classes)):
        raise ValueError(f"{path}: foreground lost in resampling")
    return result


def bbox_from_mask(mask, margin=0):
    idx = np.where(mask > 0)
    if not len(idx[0]):
        raise ValueError("Empty ROI")
    lo = [max(int(i.min()) - margin, 0) for i in idx]
    hi = [min(int(i.max()) + margin + 1, s) for i, s in zip(idx, mask.shape)]
    return lo, hi


def crop_to_bbox(img, lo, hi):
    return img[tuple(slice(a, b) for a, b in zip(lo, hi))]


def save_volume(array, affine, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    out = nib.Nifti1Image(array, affine)
    out.header.set_xyzt_units("mm")
    nib.save(out, path)


def save_roi(grid, lab, out_image_path, out_label_path, cfg):
    lo, hi = bbox_from_mask(lab, cfg.roi_margin)
    img = crop_to_bbox(np.asarray(grid.dataobj), lo, hi)
    lab = crop_to_bbox(lab, lo, hi)
    extra = np.maximum(np.array(cfg.roi_size) - img.shape, 0)
    left = extra // 2
    pads = list(zip(left, extra - left))
    offset = np.eye(4)
    offset[:3, 3] = lo - left
    affine = grid.affine @ offset
    img = np.pad(img, pads, constant_values=img.min())
    save_volume(img, affine, out_image_path)
    save_volume(np.pad(lab, pads), affine, out_label_path)
    return img.shape


def process_case(image_path, label_path, out_image_path, out_label_path, cfg):
    """Single-side ROI baseline retained for earlier experiments."""
    grid = prepare_image(nib.load(image_path), cfg)
    label = aligned_label(label_path, grid, cfg.num_classes)
    return save_roi(grid, label, out_image_path, out_label_path, cfg)


def run_preprocessing(cfg, preview=False):
    dest = Path(cfg.proc_dir)
    if dest.exists() and any(dest.iterdir()):
        raise ValueError("Use an empty --proc-dir to avoid mixing cohorts or label conventions")
    dest.mkdir(parents=True, exist_ok=True)
    cases, skipped = [], []
    if preview:
        from src.visualize import visualize_case
    for folder in sorted(p for p in Path(cfg.raw_dir).iterdir() if p.is_dir()):
        image = folder / cfg.image_name
        labels = [
            (side, folder / (folder.name + suffix))
            for side, suffix in zip(("L", "R"), cfg.label_suffixes)
        ]
        present = [(s, p) for s, p in labels if p.is_file()]
        if not image.is_file() or not present or (cfg.mode == "full" and len(present) != 2):
            skipped.append(folder.name)
            print(f"[跳过] {folder.name}: missing image or required side(s)")
            continue
        grid = prepare_image(nib.load(image), cfg)
        if cfg.mode == "full":
            # A missing contralateral annotation must never become a negative label.
            left, right = [aligned_label(p, grid, cfg.num_classes) for _, p in present]
            if np.any((left > 0) & (right > 0)):
                raise ValueError(f"{folder.name}: overlapping side masks")
            target = dest / folder.name
            # Uncompressed files allow memory-mapped patch access.
            save_volume(np.asarray(grid.dataobj), grid.affine, target / "image.nii")
            lab = np.maximum(left, right)
            save_volume(lab, grid.affine, target / "label.nii")
            if preview:
                visualize_case(
                    np.asarray(grid.dataobj),
                    lab,
                    None,
                    target / "alignment.png",
                    title=folder.name,
                    num_classes=cfg.num_classes,
                )
            cases.append(target.name)
        else:
            for side, path in present:
                target = dest / f"{folder.name}_{side}"
                lab = aligned_label(path, grid, cfg.num_classes)
                save_roi(grid, lab, target / "image.nii.gz", target / "label.nii.gz", cfg)
                if preview:
                    visualize_case(
                        np.asarray(grid.dataobj),
                        lab,
                        None,
                        target / "alignment.png",
                        title=target.name,
                        num_classes=cfg.num_classes,
                    )
                cases.append(target.name)
        print(f"[完成] {folder.name}")
    if not cases:
        raise ValueError("No eligible cases")
    metadata = {
        "mode": cfg.mode,
        "num_classes": cfg.num_classes,
        "cases": cases,
        "target_spacing": cfg.target_spacing,
        "clip_range": cfg.clip_range,
        "skipped": skipped,
    }
    (dest / "dataset.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved {len(cases)} samples; skipped {len(skipped)} patients")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", default=CFG.raw_dir)
    parser.add_argument("--proc-dir", default=CFG.proc_dir)
    parser.add_argument("--mode", choices=("roi", "full"), default=CFG.mode)
    parser.add_argument("--classes", type=int, choices=(2, 3), default=CFG.num_classes)
    parser.add_argument("--preview", action="store_true", help="Save reference overlays for QC")
    args = parser.parse_args()
    run_preprocessing(
        replace(
            CFG,
            raw_dir=args.raw_dir,
            proc_dir=args.proc_dir,
            mode=args.mode,
            num_classes=args.classes,
        ),
        preview=args.preview,
    )
