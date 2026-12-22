"""Evaluate complete held-out scans or single-side ROIs using the saved split."""

import argparse
import csv
import json
from dataclasses import fields, replace
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from src.config import CFG, Config
from src.data.dataset import check_dataset, load_pair, split_by_patient
from src.data.preprocess import save_volume
from src.infer import segment
from src.metrics import evaluate_case
from src.models.unet3d import build_model


def load_model(ckpt_path, device="cpu"):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    names = {f.name for f in fields(Config)}
    cfg = Config(**{k: v for k, v in ckpt["cfg"].items() if k in names})
    model = build_model(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, cfg, ckpt


def held_out_samples(samples, cfg, split):
    if split is None:
        print("Legacy checkpoint: reconstructing split from saved ratios and seed. Verify cohort.")
        return split_by_patient(samples, cfg.val_ratio, cfg.test_ratio, cfg.seed)[2]
    by_id = {s[2]: s for s in samples}
    saved = split["train"] + split["val"] + split["test"]
    if sorted(by_id) != sorted(saved) or not split["test"]:
        raise ValueError("Dataset differs from checkpoint split; use the original cohort")
    return [by_id[key] for key in split["test"]]


def case_row(cid, pred, gt, spacing, classes):
    scores = evaluate_case(pred, gt, spacing, range(1, classes))
    row = {"case": cid}
    for c, metrics in scores.items():
        row[f"class{c}_empty_prediction"] = not bool(np.any(pred == c))
        for name, value in metrics.items():
            row[f"class{c}_{name}"] = value if np.isfinite(value) else None
    return row


def summarise(rows):
    summary = {}
    for key in rows[0]:
        if key == "case":
            continue
        values = [r[key] for r in rows if r[key] is not None]
        if key.endswith("_empty_prediction"):
            summary[key] = {"count": sum(values), "total": len(rows)}
        else:
            summary[key] = {
                "mean": float(np.mean(values)) if values else None,
                "std": float(np.std(values)) if values else None,
                "n": len(values),
                "missing": len(rows) - len(values),
            }
    return summary


def evaluate_test_set(cfg, ckpt_path, out_dir, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, saved, ckpt = load_model(ckpt_path, device)
    # The caller may move the data, but cannot silently change the split or inference settings.
    samples = check_dataset(replace(saved, proc_dir=cfg.proc_dir))
    cases = held_out_samples(samples, saved, ckpt.get("split"))
    out = Path(out_dir)
    rows = []
    for img_path, lab_path, cid in cases:
        image, gt, ref = load_pair(img_path, lab_path, saved.num_classes)
        pred = segment(model, image, saved, device)
        save_volume(pred, ref.affine, out / cid / "pred.nii.gz")
        rows.append(case_row(cid, pred, gt, nib.affines.voxel_sizes(ref.affine), saved.num_classes))
        print(rows[-1])

    summary = summarise(rows)
    with (out / "test_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "per_case": rows,
        "summary": summary,
        "mode": saved.mode,
        "unit": "patient" if saved.mode == "full" else "roi",
        "labels": {1: "TMJ"} if saved.num_classes == 2 else {1: "condyle", 2: "fossa"},
        "checkpoint": Path(ckpt_path).name,
        "ckpt_epoch": ckpt.get("epoch"),
        "ckpt_val_dice": ckpt.get("val_dice"),
        "split_saved": "split" in ckpt,
    }
    (out / "test_metrics_summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out", default="outputs/test_metrics")
    parser.add_argument("--proc-dir", "--proc_dir", default=CFG.proc_dir)
    args = parser.parse_args()
    evaluate_test_set(replace(CFG, proc_dir=args.proc_dir), args.ckpt, args.out)
