from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.dataset import PhysicalAISafetyDataset
from src.model import GeometricRGBDNet, compute_multitask_loss
from src.train_gbdt import (
    DATA_RAW,
    MODELS_DIR,
    SEED,
    SUBMISSIONS_DIR,
    TARGET_COLS,
    competition_score,
    enforce_monotonicity,
)


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict_loader(model: GeometricRGBDNet, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    preds_all = []
    for batch in loader:
        frames = batch["frames"].to(device, non_blocking=True)
        kinematics = batch["kinematics"].to(device, non_blocking=True)
        out = model(frames, kinematics)
        preds_all.append(out["preds"].cpu().numpy())
    return np.concatenate(preds_all, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv", type=Path, default=DATA_RAW / "Train.csv")
    parser.add_argument("--folds_csv", type=Path, default=DATA_RAW / "train_folds.csv")
    parser.add_argument("--test_csv", type=Path, default=DATA_RAW / "Test.csv")
    parser.add_argument("--annotations_dir", type=Path, default=DATA_RAW / "TrainInputs" / "annotations")
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--tag", type=str, default="geom_rgbd_v1")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training GeometricRGBDNet on device: {device}")

    train_df = pd.read_csv(args.train_csv)
    folds_df = pd.read_csv(args.folds_csv)
    merged = train_df.merge(folds_df[["ID", "fold"]], on="ID", how="left")
    y_true = merged[TARGET_COLS].to_numpy(dtype=np.float32)
    folds = merged["fold"].to_numpy()

    oof_preds = np.zeros_like(y_true)
    ckpt_paths = []

    for fold in sorted(np.unique(folds)):
        seed_everything(SEED + int(fold))
        tr_df = merged[merged["fold"] != fold].reset_index(drop=True)
        va_df = merged[merged["fold"] == fold].reset_index(drop=True)
        va_indices = np.where(folds == fold)[0]

        tr_ds = PhysicalAISafetyDataset(tr_df, args.train_csv.parent, args.annotations_dir, is_train=True)
        va_ds = PhysicalAISafetyDataset(va_df, args.train_csv.parent, args.annotations_dir, is_train=False)

        tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
        va_loader = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

        model = GeometricRGBDNet().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

        best_score = -1.0
        best_va_preds = None
        ckpt_path = MODELS_DIR / f"{args.tag}_fold{int(fold)}.pt"

        for epoch in range(1, args.epochs + 1):
            model.train()
            for batch in tr_loader:
                optimizer.zero_grad(set_to_none=True)
                frames = batch["frames"].to(device, non_blocking=True)
                kinematics = batch["kinematics"].to(device, non_blocking=True)
                batch_dev = {
                    "target": batch["target"].to(device, non_blocking=True),
                    "has_ann": batch["has_ann"].to(device, non_blocking=True),
                    "human_mask": batch["human_mask"].to(device, non_blocking=True),
                    "human_pos": batch["human_pos"].to(device, non_blocking=True),
                }
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    out = model(frames, kinematics)
                    losses = compute_multitask_loss(out, batch_dev)

                scaler.scale(losses["total"]).backward()
                scaler.step(optimizer)
                scaler.update()

            scheduler.step()
            va_preds = predict_loader(model, va_loader, device)
            va_mono = enforce_monotonicity(va_preds)
            va_score, _ = competition_score(y_true[va_indices], va_mono)

            if va_score > best_score:
                best_score = va_score
                best_va_preds = va_mono
                torch.save(model.state_dict(), ckpt_path)

        oof_preds[va_indices] = best_va_preds
        ckpt_paths.append(ckpt_path)
        print(f"Fold {int(fold)} | Best Monotonic Score: {best_score:.6f}")

    mono_oof = enforce_monotonicity(oof_preds)
    full_score, col_rmses = competition_score(y_true, mono_oof)
    print(f"\n=== 9-FOLD CV RESULTS ({args.tag}) ===")
    print(f"Monotonic OOF Score : {full_score:.6f}")
    for col, r in zip(TARGET_COLS, col_rmses):
        print(f"  {col:18s}: RMSE = {r:.5f}")

    np.save(MODELS_DIR / f"oof_{args.tag}.npy", mono_oof)

    if args.test_csv is not None and args.test_csv.exists():
        test_df = pd.read_csv(args.test_csv)
        test_ds = PhysicalAISafetyDataset(test_df, args.test_csv.parent, annotations_dir=None, is_train=False)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size * 2, shuffle=False, num_workers=args.num_workers, pin_memory=True)

        fold_test_preds = []
        for ckpt in ckpt_paths:
            model = GeometricRGBDNet().to(device)
            model.load_state_dict(torch.load(ckpt, map_location=device))
            fold_test_preds.append(predict_loader(model, test_loader, device))

        test_preds = enforce_monotonicity(np.mean(fold_test_preds, axis=0))
        sub = pd.DataFrame(test_preds, columns=TARGET_COLS)
        sub.insert(0, "ID", test_df["ID"].to_numpy())
        sub_path = SUBMISSIONS_DIR / f"sub_{args.tag}_cv{full_score:.5f}.csv"
        sub.to_csv(sub_path, index=False)
        print(f"Saved verified submission ({len(sub)} rows) to {sub_path}")


if __name__ == "__main__":
    main()