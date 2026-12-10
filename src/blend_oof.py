from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from src.train_gbdt import (
    DATA_RAW,
    MODELS_DIR,
    SUBMISSIONS_DIR,
    TARGET_COLS,
    competition_score,
    enforce_monotonicity,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv", type=Path, default=DATA_RAW / "Train.csv")
    parser.add_argument("--folds_csv", type=Path, default=DATA_RAW / "train_folds.csv")
    parser.add_argument("--oof_a", type=Path, default=MODELS_DIR / "oof_baseline_et_et.npy")
    parser.add_argument("--oof_b", type=Path, default=MODELS_DIR / "oof_baseline_hgb_hgb.npy")
    parser.add_argument("--sub_a", type=Path, default=SUBMISSIONS_DIR / "sub_baseline_et_et_cv0.76610.csv")
    parser.add_argument("--sub_b", type=Path, default=SUBMISSIONS_DIR / "sub_baseline_hgb_hgb_cv0.76020.csv")
    parser.add_argument("--tag", type=str, default="blend_et_hgb")
    args = parser.parse_args()

    train_df = pd.read_csv(args.train_csv)
    folds_df = pd.read_csv(args.folds_csv)
    merged = train_df.merge(folds_df[["ID", "fold"]], on="ID", how="left")
    y = merged[TARGET_COLS].to_numpy(dtype=np.float32)
    folds = merged["fold"].to_numpy()

    oof_a = np.load(args.oof_a)
    oof_b = np.load(args.oof_b)

    score_a, _ = competition_score(y, oof_a)
    score_b, _ = competition_score(y, oof_b)

    # Nested OOF weight optimization per target column (0.00 to 1.00 in steps of 0.02)
    grid = np.linspace(0.0, 1.0, 51)
    nested_oof = np.zeros_like(y)
    fold_weights = []

    for f in sorted(np.unique(folds)):
        tr = folds != f
        va = folds == f
        w_f = np.zeros(len(TARGET_COLS), dtype=np.float32)
        for j in range(len(TARGET_COLS)):
            best_w, best_rmse = 1.0, 1e9
            for w in grid:
                pred = w * oof_a[tr, j] + (1.0 - w) * oof_b[tr, j]
                rmse = float(np.sqrt(np.mean((y[tr, j] - pred) ** 2)))
                if rmse < best_rmse:
                    best_rmse = rmse
                    best_w = float(w)
            w_f[j] = best_w
            nested_oof[va, j] = best_w * oof_a[va, j] + (1.0 - best_w) * oof_b[va, j]
        fold_weights.append(w_f)

    mean_weights = np.mean(fold_weights, axis=0)
    raw_blend_score, _ = competition_score(y, nested_oof)
    mono_blend = enforce_monotonicity(nested_oof)
    mono_blend_score, col_rmses = competition_score(y, mono_blend)

    print(f"Model A OOF Score   : {score_a:.6f}")
    print(f"Model B OOF Score   : {score_b:.6f}")
    print(f"Raw Blend OOF Score : {raw_blend_score:.6f}")
    print(f"Mono Blend OOF Score: {mono_blend_score:.6f}\n")
    print("Per-target optimal weight on Model A (ET) & Monotonic RMSE:")
    for col, w, r in zip(TARGET_COLS, mean_weights, col_rmses):
        print(f"  {col:18s}: w_ET = {w:.2f} | RMSE = {r:.5f}")

    np.save(MODELS_DIR / f"oof_{args.tag}.npy", mono_blend)

    if args.sub_a.exists() and args.sub_b.exists():
        sub_a = pd.read_csv(args.sub_a)
        sub_b = pd.read_csv(args.sub_b)
        assert (sub_a["ID"].values == sub_b["ID"].values).all(), "Submission ID ordering mismatch!"

        blended_test = np.zeros((len(sub_a), len(TARGET_COLS)), dtype=np.float32)
        for j, col in enumerate(TARGET_COLS):
            w = float(mean_weights[j])
            blended_test[:, j] = w * sub_a[col].to_numpy(dtype=np.float32) + (1.0 - w) * sub_b[col].to_numpy(dtype=np.float32)

        blended_test = enforce_monotonicity(blended_test)
        out_df = pd.DataFrame(blended_test, columns=TARGET_COLS)
        out_df.insert(0, "ID", sub_a["ID"].to_numpy())
        out_path = SUBMISSIONS_DIR / f"sub_{args.tag}_cv{mono_blend_score:.5f}.csv"
        out_df.to_csv(out_path, index=False)
        print(f"\nSaved blended submission ({len(out_df)} rows) to {out_path}")


if __name__ == "__main__":
    main()