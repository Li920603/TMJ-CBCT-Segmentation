"""Predict on an unlabelled raw NIfTI scan or a preprocessed image."""

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from nibabel.processing import resample_from_to

from src.data.preprocess import aligned_label, check_volume, prepare_image, save_volume
from src.evaluate import load_model
from src.infer import segment
from src.metrics import evaluate_case
from src.visualize import visualize_case


def predict(image_path, ckpt_path, out_dir, label_path=None, device=None, raw=False):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, _ = load_model(ckpt_path, device)
    if raw and cfg.mode != "full":
        raise ValueError("--raw requires a full-volume checkpoint, not a label-cropped ROI model")
    ref = nib.load(image_path)
    check_volume(ref)
    grid = prepare_image(ref, cfg) if raw else ref
    image = grid.get_fdata(dtype=np.float32)
    pred = segment(model, image, cfg, device)
    output = pred
    if raw:
        # Return discrete labels to the exact native grid (including flips and obliquity).
        restored = resample_from_to(
            nib.Nifti1Image(pred, grid.affine), ref, order=0, mode="grid-constant"
        )
        output = np.asarray(restored.dataobj, dtype=np.uint8)

    name = Path(image_path).name.removesuffix(".gz").removesuffix(".nii")
    cid = (Path(image_path).parent.name or "case") if name == "image" else name
    dest = Path(out_dir)
    save_volume(output, ref.affine, dest / f"{cid}_pred.nii.gz")
    # Reference is optional and is only read after the prediction has been produced.
    gt = None
    if label_path:
        gt = aligned_label(label_path, grid, cfg.num_classes)
        scores = evaluate_case(
            pred, gt, nib.affines.voxel_sizes(grid.affine), range(1, cfg.num_classes)
        )
        print("Metrics on model grid:", scores)
    visualize_case(
        image,
        gt,
        pred,
        dest / f"{cid}_vis.png",
        title=f"{cfg.mode.upper()} - {cid}",
        num_classes=cfg.num_classes,
    )
    print(f"Prediction and preview saved to {dest}")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out", default="outputs/predictions")
    parser.add_argument("--label", help="Optional matching reference for scoring only")
    parser.add_argument("--raw", action="store_true", help="Unprocessed whole CBCT NIfTI")
    args = parser.parse_args()
    predict(args.image, args.ckpt, args.out, args.label, raw=args.raw)
