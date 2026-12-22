"""Train on sampled patches. Select checkpoints using complete validation ROIs or scans."""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler

from src.config import CFG
from src.data.dataset import TMJDataset, check_dataset, load_pair, split_by_patient
from src.infer import segment
from src.losses import DiceCELoss
from src.metrics import dice_coefficient
from src.models.unet3d import build_model


def cosine_lr(optimizer, base_lr, step, total_steps, warmup=10):
    if step < warmup:
        lr = base_lr * (step + 1) / warmup
    else:
        t = (step - warmup) / max(total_steps - warmup, 1)
        lr = base_lr * 0.5 * (1 + np.cos(np.pi * t))
    for group in optimizer.param_groups:
        group["lr"] = lr
    return float(lr)


def validate(model, samples, cfg, device):
    """Equal weight per sample and foreground class; no random foreground crop."""
    scores = []
    for img_path, lab_path, _ in samples:
        image, gt, _ = load_pair(img_path, lab_path, cfg.num_classes)
        pred = segment(model, image, cfg, device)
        scores.append([dice_coefficient(pred, gt, c) for c in range(1, cfg.num_classes)])
    return np.mean(scores, axis=0).tolist()


def train(cfg=CFG):
    if min(cfg.epochs, cfg.iters_per_epoch, cfg.batch_size) < 1 or cfg.num_workers < 0:
        raise ValueError("Invalid training schedule or worker count")
    if len(set(cfg.patch_size)) != 1 or cfg.patch_size[0] < 2 ** (cfg.num_levels - 1):
        raise ValueError("Use cubic patches large enough for the encoder")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    samples = check_dataset(cfg)
    groups = split_by_patient(samples, cfg.val_ratio, cfg.test_ratio, cfg.seed)
    split = {key: [s[2] for s in group] for key, group in zip(("train", "val", "test"), groups)}
    print("Samples:", {k: len(v) for k, v in split.items()})
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ckpt_path = out / "best_model.pt"
    if (out / "split.json").exists():
        previous = json.loads((out / "split.json").read_text(encoding="utf-8"))
        if previous != split:
            raise ValueError("Output already contains a different split; choose a new --out")
    (out / "split.json").write_text(json.dumps(split, indent=2), encoding="utf-8")

    ds = TMJDataset(
        groups[0], cfg.patch_size, cfg.pos_sample_prob, augment=True, num_classes=cfg.num_classes
    )
    # Exactly this many updates per epoch, independent of cohort size.
    sampler = RandomSampler(ds, replacement=True, num_samples=cfg.iters_per_epoch * cfg.batch_size)
    loader = DataLoader(
        ds,
        cfg.batch_size,
        sampler=sampler,
        num_workers=cfg.num_workers,
        persistent_workers=cfg.num_workers > 0,
        pin_memory=device == "cuda",
    )
    model = build_model(cfg).to(device)
    criterion = DiceCELoss(cfg.num_classes, cfg.dice_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    amp = cfg.amp and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    log = []
    best_dice, bad_epochs = -1.0, 0
    total_steps = len(loader) * cfg.epochs
    step = 0

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        t0 = time.monotonic()
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        losses = []
        for img, lab in loader:
            lr = cosine_lr(optimizer, cfg.lr, step, total_steps)
            img, lab = img.to(device), lab.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp):
                loss = criterion(model(img), lab)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at step {step}")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(loss.item())
            step += 1
        per_class = validate(model, groups[1], cfg, device)
        score = float(np.mean(per_class))
        peak = torch.cuda.max_memory_allocated() if device == "cuda" else None
        log.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(losses)),
                "val_dice": score,
                "val_dice_per_class": per_class,
                "lr": lr,
                "peak_cuda_bytes": peak,
                "seconds": time.monotonic() - t0,
            }
        )
        print(f"[{epoch:03d}/{cfg.epochs}] loss={np.mean(losses):.4f} val_Dice={score:.4f}")
        (out / "train_log.json").write_text(
            json.dumps(log, indent=2, allow_nan=False), encoding="utf-8"
        )
        if score > best_dice:
            best_dice, bad_epochs = score, 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "cfg": vars(cfg),
                    "split": split,
                    "epoch": epoch,
                    "val_dice": score,
                },
                ckpt_path,
            )
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.early_stop_patience:
                print("Early stopping")
                break
    print(f"Best validation Dice = {best_dice:.4f}, checkpoint: {ckpt_path}")
    return best_dice


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--proc-dir", default=CFG.proc_dir)
    parser.add_argument("--out", default=CFG.out_dir)
    parser.add_argument("--patch", type=int, default=CFG.patch_size[0])
    parser.add_argument("--epochs", type=int, default=CFG.epochs)
    parser.add_argument("--steps", type=int, default=CFG.iters_per_epoch)
    parser.add_argument("--batch-size", type=int, default=CFG.batch_size)
    parser.add_argument("--workers", type=int, default=CFG.num_workers)
    args = parser.parse_args()
    manifest = Path(args.proc_dir) / "dataset.json"
    if not manifest.is_file():
        parser.error("Missing dataset.json; re-run preprocessing in a fresh directory")
    meta = json.loads(manifest.read_text(encoding="utf-8"))
    train(
        replace(
            CFG,
            mode=meta["mode"],
            num_classes=meta["num_classes"],
            proc_dir=args.proc_dir,
            out_dir=args.out,
            patch_size=(args.patch,) * 3,
            epochs=args.epochs,
            iters_per_epoch=args.steps,
            batch_size=args.batch_size,
            num_workers=args.workers,
        )
    )
