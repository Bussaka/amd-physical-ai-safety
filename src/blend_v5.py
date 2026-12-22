from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.train_gbdt import (
    DATA_RAW,
    MODELS_DIR,
    SUBMISSIONS_DIR,
    TARGET_COLS,
    competition_score,
    enforce_monotonicity,
)


def find_convex_weights(
    oof_list: List[np.ndarray],
    y_col: np.ndarray,
    l2_alpha: float = 0.0,
) -> np.ndarray:
    """Solve min_w RMSE(sum_k w_k * oof_k, y_col) + l2_alpha * ||w - 1/k||^2."""
    k = len(oof_list)
    if k == 1:
        return np.array([1.0], dtype=np.float64)

    preds_mat = np.column_stack(oof_list)
    w_uniform = np.ones(k, dtype=np.float64) / k

    def loss_fn(w: np.ndarray) -> float:
        blend = preds_mat @ w
        rmse = float(np.sqrt(np.mean((y_col - blend) ** 2)))
        reg = l2_alpha * float(np.sum((w - w_uniform) ** 2))
        return rmse + reg

    bounds = [(0.0, 1.0)] * k
    constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    res = minimize(loss_fn, w_uniform, method="SLSQP", bounds=bounds, constraints=constraints)
    return res.x if res.success else w_uniform


def run_strategy(
    name: str,
    active_names: List[str],
    active_oofs: List[np.ndarray],
    y: np.ndarray,
    folds: np.ndarray,
    allowed_map: Dict[str, List[int]],
    l2_alpha: float,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    nested_oof = np.zeros_like(y)
    fold_weights = []
    unique_folds = sorted(np.unique(folds))

    for f in unique_folds:
        tr = folds != f
        va = folds == f
        w_f = np.zeros((len(TARGET_COLS), len(active_names)), dtype=np.float64)
        for j, col in enumerate(TARGET_COLS):
            idx = allowed_map[col]
            tr_cols = [active_oofs[k][tr, j] for k in idx]
            va_cols = np.column_stack([active_oofs[k][va, j] for k in idx])
            w_sub = find_convex_weights(tr_cols, y[tr, j], l2_alpha=l2_alpha)
            for pos, k in enumerate(idx):
                w_f[j, k] = w_sub[pos]
            nested_oof[va, j] = va_cols @ w_sub
        fold_weights.append(w_f)

    mean_weights = np.mean(fold_weights, axis=0)
    mono_oof = enforce_monotonicity(nested_oof)
    score, col_rmses = competition_score(y, mono_oof)
    return score, col_rmses, mean_weights, mono_oof


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv", type=Path, default=DATA_RAW / "Train.csv")
    parser.add_argument("--folds_csv", type=Path, default=DATA_RAW / "train_folds.csv")
    parser.add_argument("--l2", type=float, default=0.002)
    parser.add_argument("--tag", type=str, default="ensemble_v5")
    args = parser.parse_args()

    candidates: List[Tuple[str, Path, str]] = [
        ("ET_v1", MODELS_DIR / "oof_baseline_et_et.npy", "sub_baseline_et_et_*.csv"),
        ("HGB_v1", MODELS_DIR / "oof_baseline_hgb_hgb.npy", "sub_baseline_hgb_hgb_*.csv"),
        ("phys_v2", MODELS_DIR / "oof_phys_v2_blend.npy", "sub_phys_v2_blend_*.csv"),
        ("RGBD_Net", MODELS_DIR / "oof_geom_rgbd_v1.npy", "sub_geom_rgbd_v1_*.csv"),
    ]

    active_names, active_oofs, active_subs = [], [], []
    for name, oof_p, sub_pattern in candidates:
        sub_matches = sorted(SUBMISSIONS_DIR.glob(sub_pattern))
        if oof_p.exists() and sub_matches:
            active_names.append(name)
            active_oofs.append(np.load(oof_p))
            active_subs.append(pd.read_csv(sub_matches[-1]))

    train_df = pd.read_csv(args.train_csv)
    folds_df = pd.read_csv(args.folds_csv)
    merged = train_df.merge(folds_df[["ID", "fold"]], on="ID", how="left")
    y = merged[TARGET_COLS].to_numpy(dtype=np.float32)
    folds = merged["fold"].to_numpy()

    all_idx = list(range(len(active_names)))
    no_phys_idx = [i for i, n in enumerate(active_names) if n != "phys_v2"]
    stop_targets = {"risk_slow_1s", "risk_stop_2s", "risk_stop_3s"}

    allowed_all = {col: all_idx for col in TARGET_COLS}
    allowed_pruned = {
        col: (no_phys_idx if col in stop_targets else all_idx) for col in TARGET_COLS
    }

    strategies = [
        ("v4_baseline (all, l2=0)", allowed_all, 0.0),
        ("pruned (drop phys_v2 on stop)", allowed_pruned, 0.0),
        (f"l2_reg (all, l2={args.l2})", allowed_all, args.l2),
        (f"hybrid (pruned, l2={args.l2})", allowed_pruned, args.l2),
    ]

    print("=== STRATEGY COMPARISON (9-FOLD NESTED CV) ===")
    best = None
    for s_name, a_map, alpha in strategies:
        score, col_rmses, mean_w, mono_oof = run_strategy(
            s_name, active_names, active_oofs, y, folds, a_map, alpha
        )
        print(f"  {s_name:32s}: {score:.6f}")
        if best is None or score > best[0]:
            best = (score, s_name, col_rmses, mean_w, mono_oof)

    best_score, best_name, best_rmses, best_w, best_oof = best
    print(f"\n=== WINNER: {best_name} | CV = {best_score:.6f} ===\n")
    header = "Target              | " + " | ".join(f"{n:>10s}" for n in active_names) + " |   RMSE"
    print(header)
    print("-" * len(header))
    for j, col in enumerate(TARGET_COLS):
        w_str = " | ".join(f"{best_w[j, k]:10.3f}" for k in range(len(active_names)))
        print(f"{col:19s} | {w_str} | {best_rmses[j]:.5f}")

    np.save(MODELS_DIR / f"oof_{args.tag}.npy", best_oof)

    base_ids = active_subs[0]["ID"].values
    test_blend = np.zeros((len(base_ids), len(TARGET_COLS)), dtype=np.float32)
    for j, col in enumerate(TARGET_COLS):
        for k, df_sub in enumerate(active_subs):
            test_blend[:, j] += float(best_w[j, k]) * df_sub[col].to_numpy(dtype=np.float32)

    test_blend = enforce_monotonicity(test_blend)
    out_df = pd.DataFrame(test_blend, columns=TARGET_COLS)
    out_df.insert(0, "ID", base_ids)
    out_path = SUBMISSIONS_DIR / f"sub_{args.tag}_cv{best_score:.5f}.csv"
    out_df.to_csv(out_path, index=False)
    print(f"\nSaved best submission ({len(out_df)} rows) to {out_path}")


if __name__ == "__main__":
    main()
