"""Convert a single, regularly spaced, single-frame CBCT series per directory."""

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom


def load_dicom_series(case_dir):
    paths = sorted(p for p in Path(case_dir).iterdir() if p.suffix.lower() == ".dcm")
    if len(paths) < 2:
        raise ValueError("Expected at least two single-frame .dcm slices")
    headers = [pydicom.dcmread(p, stop_before_pixels=True) for p in paths]
    first = headers[0]
    orientation = np.asarray(first.ImageOrientationPatient, dtype=float).reshape(2, 3)
    spacing = np.asarray(first.PixelSpacing, dtype=float)
    if not np.allclose(orientation @ orientation.T, np.eye(2), atol=1e-4):
        raise ValueError("Invalid direction cosines")
    if not np.all(np.isfinite(spacing) & (spacing > 0)):
        raise ValueError("Invalid pixel spacing")
    for h in headers:
        if (
            h.SeriesInstanceUID != first.SeriesInstanceUID
            or (h.Rows, h.Columns) != (first.Rows, first.Columns)
            or int(getattr(h, "NumberOfFrames", 1)) != 1
            or not np.allclose(h.ImageOrientationPatient, orientation.ravel(), atol=1e-5)
            or not np.allclose(h.PixelSpacing, spacing)
        ):
            raise ValueError("Mixed series, multi-frame images or inconsistent slice geometry")

    # DICOM positions refer to the first voxel centre, in LPS millimetres.
    positions = np.asarray([h.ImagePositionPatient for h in headers], dtype=float)
    normal = np.cross(*orientation)
    order = np.argsort(positions @ normal)
    positions = positions[order]
    steps = np.diff(positions, axis=0)
    step = steps.mean(axis=0)
    if np.any(steps @ normal < 1e-4) or not np.allclose(steps, step, atol=1e-3):
        raise ValueError("Duplicate or irregular slice positions")
    lps = np.eye(4)
    lps[:3, 0] = orientation[0] * spacing[1]
    lps[:3, 1] = orientation[1] * spacing[0]
    lps[:3, 2] = step
    lps[:3, 3] = positions[0]
    volume = np.empty((first.Columns, first.Rows, len(paths)), dtype=np.float32)
    for k, idx in enumerate(order):
        ds = pydicom.dcmread(paths[idx])
        pixels = ds.pixel_array.astype(np.float32)
        volume[:, :, k] = pixels.T * float(getattr(ds, "RescaleSlope", 1)) + float(
            getattr(ds, "RescaleIntercept", 0)
        )
    result = nib.Nifti1Image(volume, np.diag([-1, -1, 1, 1]) @ lps)
    result.header.set_xyzt_units("mm")
    return result


def run_dicom_to_nifti(raw_dir, image_name="image.nii.gz", overwrite=False):
    failed = []
    for case in sorted(p for p in Path(raw_dir).iterdir() if p.is_dir()):
        out = case / image_name
        if out.exists() and not overwrite:
            print(f"[跳过已有文件] {out}")
            continue
        try:
            nii = load_dicom_series(case)
            nib.save(nii, out)
            print(f"[完成] {case.name}: shape={nii.shape} spacing={nii.header.get_zooms()[:3]}")
        except (
            OSError,
            ValueError,
            AttributeError,
            RuntimeError,
            pydicom.errors.InvalidDicomError,
        ) as exc:
            failed.append(case.name)
            print(f"[失败] {case.name}: {exc}")
    if failed:
        raise RuntimeError(
            f"Failed to convert {len(failed)} series; review geometry before training"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    run_dicom_to_nifti(args.raw_dir, overwrite=args.overwrite)
