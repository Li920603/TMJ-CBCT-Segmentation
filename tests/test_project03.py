"""Synthetic-only regression tests. No downloads, GPU or patient data."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom
import torch
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

from src.config import CFG
from src.data.dataset import split_by_patient
from src.data.dicom_to_nifti import load_dicom_series
from src.data.preprocess import (
    aligned_label,
    process_case,
    run_preprocessing,
    save_volume,
)
from src.evaluate import case_row, evaluate_test_set, held_out_samples, summarise
from src.infer import segment
from src.metrics import evaluate_case
from src.predict import predict
from src.train import train


class Project03(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cfg = replace(
            CFG,
            raw_dir=str(self.root / "raw"),
            proc_dir=str(self.root / "proc"),
            out_dir=str(self.root / "run"),
            mode="full",
            num_classes=3,
            target_spacing=(1.0, 1.0, 1.0),
            base_features=2,
            num_levels=2,
            patch_size=(12, 12, 12),
            batch_size=2,
            num_workers=0,
            iters_per_epoch=2,
            epochs=1,
            amp=False,
        )
        self.affine = np.array(
            [
                [0.0, -1.0, 0.0, 30.0],
                [1.0, 0.0, 0.0, -3.0],
                [0.0, 0.0, 1.0, 8.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )

    def make_case(self, name, right=True):
        folder = self.root / "raw" / name
        image = np.zeros((15, 18, 11), dtype=np.float32)
        for side, start in (("L", 2), ("R", 12)):
            lab = np.zeros(image.shape, dtype=np.uint8)
            lab[4:9, start : start + 3, 2:5] = 1
            lab[5:8, start : start + 3, 7:9] = 2
            image += lab * 80
            if right or side == "L":
                save_volume(lab, self.affine, folder / f"{name}-{side}.nii.gz")
        save_volume(image, self.affine, folder / "image.nii.gz")
        return folder

    def dicom_slice(self, name, z, series):
        ds = pydicom.Dataset()
        ds.file_meta = pydicom.FileMetaDataset()
        ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds.SOPClassUID, ds.SOPInstanceUID = CTImageStorage, generate_uid()
        ds.SeriesInstanceUID = series
        ds.Rows, ds.Columns = 3, 4
        ds.ImageOrientationPatient = [0, 1, 0, -1, 0, 0]
        ds.ImagePositionPatient = [10, 20, z]
        ds.PixelSpacing = [0.7, 0.4]
        ds.SliceThickness = 5
        ds.RescaleSlope, ds.RescaleIntercept = z, -1
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = ds.BitsStored = 16
        ds.HighBit, ds.PixelRepresentation = 15, 0
        ds.PixelData = np.full((3, 4), 2, dtype="<u2").tobytes()
        ds.save_as(self.root / name, enforce_file_format=True)

    def test_dicom_physical_order_lps_to_ras_and_slice_scaling(self):
        series = generate_uid()
        self.dicom_slice("first.dcm", 5, series)
        self.dicom_slice("last.dcm", 3, series)
        nii = load_dicom_series(self.root)
        np.testing.assert_array_equal(nii.get_fdata()[0, 0], [5, 9])
        np.testing.assert_allclose(
            nii.affine, [[0, 0.7, 0, -10], [-0.4, 0, 0, -20], [0, 0, 2, 3], [0, 0, 0, 1]]
        )
        self.dicom_slice("duplicate.dcm", 3, series)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            load_dicom_series(self.root)

    def test_roi_shift_and_padding_preserve_world_coordinates(self):
        # Label translated two voxels relative to the image, with nonzero padding.
        lab = np.zeros((16, 16, 16), dtype=np.uint8)
        lab[4:7, 5:8, 2:4] = 1
        image = np.roll(lab, 2, axis=0).astype(np.float32)
        transform = np.eye(4)
        transform[0, 3] = 2
        paths = [self.root / f"{i}.nii" for i in range(4)]
        save_volume(image, np.eye(4), paths[0])
        save_volume(lab, transform, paths[1])
        process_case(
            *paths,
            replace(self.cfg, mode="roi", num_classes=2, roi_margin=1, roi_size=(10, 11, 10)),
        )
        img, mask = map(nib.load, paths[2:])
        np.testing.assert_allclose(img.affine, mask.affine)
        np.testing.assert_array_equal(img.get_fdata() > 0, mask.get_fdata() > 0)
        voxel = np.argwhere(mask.get_fdata())[0]
        np.testing.assert_allclose(nib.affines.apply_affine(mask.affine, voxel), [6, 5, 2])

    def test_invalid_labels_and_geometry(self):
        grid = nib.Nifti1Image(np.zeros((5, 5, 5)), np.eye(4))
        path = self.root / "label.nii"
        mask = np.zeros(grid.shape, dtype=np.uint8)
        mask[1, 1, 1] = 1
        save_volume(mask, np.eye(4), path)
        with self.assertRaisesRegex(ValueError, "three classes"):
            aligned_label(path, grid, 3)
        affine = np.eye(4)
        affine[0, 3] = 100
        save_volume(mask, affine, path)
        with self.assertRaisesRegex(ValueError, "outside image"):
            aligned_label(path, grid, 2)

    def test_bilateral_sliding_window_retains_all_structures(self):
        class Echo(torch.nn.Module):
            def forward(self, x):
                return torch.cat([-(x - c).abs() for c in range(3)], dim=1)

        volume = np.zeros((23, 15, 10), dtype=np.float32)
        volume[1:4, 2:5, 4] = volume[-3:, 3:5, 4] = 1
        volume[1:5, 2:4, 6] = volume[-2:, 4:6, 6] = 2
        np.testing.assert_array_equal(segment(Echo(), volume, self.cfg, "cpu"), volume)
        with self.assertRaisesRegex(ValueError, "overlap"):
            segment(Echo(), volume, replace(self.cfg, sw_overlap=1.0), "cpu")

    def test_misses_are_explicit_and_distances_are_physical(self):
        gt = np.zeros((4, 4, 4), dtype=np.uint8)
        gt[1, 1, 1] = 1
        pred = np.roll(gt, 1, axis=1)
        m = evaluate_case(pred, gt, (0.5, 2.0, 3.0))[1]
        self.assertEqual((m["hd95"], m["asd"]), (2.0, 2.0))
        row = case_row("empty", np.zeros_like(gt), gt, (1, 1, 1), 2)
        report = summarise([row])
        self.assertEqual(row["class1_dice"], 0)
        self.assertEqual(report["class1_empty_prediction"]["count"], 1)
        self.assertIsNone(report["class1_hd95"]["mean"])
        self.assertEqual(report["class1_hd95"]["missing"], 1)
        json.dumps([row, report], allow_nan=False)

    def test_split_lock_and_insufficient_cohort(self):
        samples = [("i", "l", str(i)) for i in range(4)]
        split = {"train": ["2", "1"], "val": ["3"], "test": ["0"]}
        self.assertEqual(held_out_samples(samples[::-1], self.cfg, split), [samples[0]])
        with self.assertRaisesRegex(ValueError, "differs"):
            held_out_samples(samples[1:], self.cfg, split)
        with self.assertRaisesRegex(ValueError, "non-empty"):
            split_by_patient(samples[:2], 0.15, 0.15, 42)

    def test_binary_full_volume_uses_both_sides_and_qc(self):
        self.make_case("both")
        cfg = replace(self.cfg, num_classes=2)
        run_preprocessing(cfg, preview=True)
        dest = self.root / "proc" / "both"
        self.assertTrue((dest / "alignment.png").is_file())
        mask = nib.load(dest / "label.nii").get_fdata()
        self.assertEqual(mask.max(), 1)
        self.assertEqual(mask.sum(), 2 * (5 * 3 * 3 + 3 * 3 * 2))
        with self.assertRaisesRegex(ValueError, "empty"):
            run_preprocessing(cfg)

    def test_three_class_training_to_unlabelled_native_prediction(self):
        for cid in ("a", "b", "c"):
            self.make_case(cid)
        self.make_case("incomplete", right=False)
        run_preprocessing(self.cfg)
        metadata = json.loads((self.root / "proc/dataset.json").read_text())
        self.assertEqual(metadata["skipped"], ["incomplete"])
        self.assertEqual(metadata["cases"], ["a", "b", "c"])
        train(self.cfg)
        out = self.root / "run"
        ckpt = out / "best_model.pt"
        # Evaluation must still use the saved test ID after changing runtime defaults.
        evaluate_test_set(replace(self.cfg, seed=99), ckpt, out, device="cpu")
        report = json.loads((out / "test_metrics_summary.json").read_text())
        cid = json.loads((out / "split.json").read_text())["test"][0]
        self.assertEqual(report["per_case"][0]["case"], cid)
        self.assertIn("class2_dice", report["summary"])
        src = self.root / "raw" / cid / "image.nii.gz"
        # The prediction directory has no reference labels.
        scan = self.root / "unseen.nii.gz"
        scan.write_bytes(src.read_bytes())
        predict(scan, ckpt, out, device="cpu", raw=True)
        result = nib.load(out / "unseen_pred.nii.gz")
        self.assertEqual(result.shape, nib.load(src).shape)
        np.testing.assert_allclose(result.affine, self.affine)
        on_grid = nib.as_closest_canonical(result).get_fdata()
        np.testing.assert_array_equal(on_grid, nib.load(out / cid / "pred.nii.gz").get_fdata())
        self.assertTrue((out / "unseen_vis.png").is_file())


if __name__ == "__main__":
    unittest.main()
