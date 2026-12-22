from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor

from src.train_gbdt import (
    DATA_RAW,
    MODELS_DIR,
    SUBMISSIONS_DIR,
    TARGET_COLS,
    competition_score,
    enforce_monotonicity,
)


def fit_and_save_model(name: str, make_model, X_tr: np.ndarray, X_te: np.ndarray, y: np.ndarray, folds: np.ndarray, test_ids: np.ndarray):
    oof = np.zeros_like(y, dtype=np.float32)
    test_preds = np.zeros((len(test_ids), len(TARGET_COLS)), dtype=np.float32)
    unique_folds = sorted(np.unique(folds))

    for f in unique_folds:
        tr = folds != f
        va = folds == f
        for j in range(len(TARGET_COLS)):
            model = make_model(f * 100 + j)
            model.fit(X_tr[tr], y[tr, j])
            oof[va, j] = model.predict(X_tr[va])
            test_preds[:, j] += model.predict(X_te) / len(unique_folds)

    oof_mono = enforce_monotonicity(oof)
    test_mono = enforce_monotonicity(test_preds)
    score, _ = competition_score(y, oof_mono)

    np.save(MODELS_DIR / f"oof_{name}.npy", oof_mono)
    out_df = pd.DataFrame(test_mono, columns=TARGET_COLS)
    out_df.insert(0, "ID", test_ids)
    out_path = SUBMISSIONS_DIR / f"sub_{name}_cv{score:.5f}.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved {name:16s} | 9-fold CV = {score:.6f} -> {out_path.name}")
    return oof_mono, out_df


def find_convex_weights(oof_list, y_col, l2_alpha=0.0):
    k = len(oof_list)
    preds_mat = np.column_stack(oof_list)
    w_u = np.ones(k, dtype=np.float64) / k

    def loss_fn(w):
        rmse = float(np.sqrt(np.mean((y_col - preds_mat @ w) ** 2)))
        return rmse + l2_alpha * float(np.sum((w - w_u) ** 2))

    res = minimize(
        loss_fn,
        w_u,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    )
    return res.x if res.success else w_u


def run_blend(active_names, active_oofs, y, folds, allowed_map, l2_alpha=0.0):
    nested_oof = np.zeros_like(y)
    fold_weights = []
    for f in sorted(np.unique(folds)):
        tr, va = folds != f, folds == f
        w_f = np.zeros((len(TARGET_COLS), len(active_names)), dtype=np.float64)
        for j, col in enumerate(TARGET_COLS):
            idx = allowed_map[col]
            w_sub = find_convex_weights([active_oofs[k][tr, j] for k in idx], y[tr, j], l2_alpha)
            for pos, k in enumerate(idx):
                w_f[j, k] = w_sub[pos]
            nested_oof[va, j] = np.column_stack([active_oofs[k][va, j] for k in idx]) @ w_sub
        fold_weights.append(w_f)
    mono = enforce_monotonicity(nested_oof)
    score, rmses = competition_score(y, mono)
    return score, rmses, np.mean(fold_weights, axis=0), mono


def main():
    X_tr = np.load(MODELS_DIR / "X_train_phys_v2.npy")
    X_te = np.load(MODELS_DIR / "X_test_phys_v2.npy")
    tr_df = pd.read_csv(DATA_RAW / "Train.csv").merge(
        pd.read_csv(DATA_RAW / "train_folds.csv")[["ID", "fold"]], on="ID", how="left"
    )
    te_df = pd.read_csv(DATA_RAW / "Test.csv")
    y = tr_df[TARGET_COLS].to_numpy(np.float32)
    folds = tr_df["fold"].to_numpy()
    test_ids = te_df["ID"].values

    print("=== EXPORTING SEPARATE phys_v2 MODELS ===")
    oof_et_p2, sub_et_p2 = fit_and_save_model(
        "phys_v2_et_sep",
        lambda seed: ExtraTreesRegressor(
            n_estimators=400, min_samples_leaf=2, max_features="sqrt", random_state=seed, n_jobs=-1
        ),
        X_tr, X_te, y, folds, test_ids,
    )
    oof_hgb_p2, sub_hgb_p2 = fit_and_save_model(
        "phys_v2_hgb_sep",
        lambda seed: HistGradientBoostingRegressor(
            max_iter=350, learning_rate=0.04, max_depth=6, l2_regularization=1.0, random_state=seed
        ),
        X_tr, X_te, y, folds, test_ids,
    )

    # Load existing models
    def load_pair(name, oof_name, sub_glob):
        sub_p = sorted(SUBMISSIONS_DIR.glob(sub_glob))[-1]
        return name, np.load(MODELS_DIR / oof_name), pd.read_csv(sub_p)

    models = [
        load_pair("ET_v1", "oof_baseline_et_et.npy", "sub_baseline_et_et_*.csv"),
        load_pair("HGB_v1", "oof_baseline_hgb_hgb.npy", "sub_baseline_hgb_hgb_*.csv"),
        ("ET_phys_v2", oof_et_p2, sub_et_p2),
        ("HGB_phys_v2", oof_hgb_p2, sub_hgb_p2),
        load_pair("RGBD_Net", "oof_geom_rgbd_v1.npy", "sub_geom_rgbd_v1_*.csv"),
    ]
    names = [m[0] for m in models]
    oofs = [m[1] for m in models]
    subs = [m[2] for m in models]

    all_idx = list(range(len(names)))
    no_phys_idx = [i for i, n in enumerate(names) if "phys_v2" not in n]
    stop_targets = {"risk_slow_1s", "risk_stop_2s", "risk_stop_3s"}
    allowed_all = {c: all_idx for c in TARGET_COLS}
    allowed_pruned = {c: (no_phys_idx if c in stop_targets else all_idx) for c in TARGET_COLS}

    print("\n=== 5-MODEL STRATEGY COMPARISON (9-FOLD NESTED CV) ===")
    best = None
    for s_name, a_map, alpha in [
        ("5m_all (l2=0)", allowed_all, 0.0),
        ("5m_pruned (drop phys_v2 stop)", allowed_pruned, 0.0),
        ("5m_l2_reg (all, l2=0.002)", allowed_all, 0.002),
        ("5m_hybrid (pruned, l2=0.002)", allowed_pruned, 0.002),
    ]:
        sc, rmses, w, mono = run_blend(names, oofs, y, folds, a_map, alpha)
        print(f"  {s_name:32s}: {sc:.6f}")
        if best is None or sc > best[0]:
            best = (sc, s_name, rmses, w, mono)

    sc, s_name, rmses, w, mono = best
    print(f"\n=== WINNER: {s_name} | CV = {sc:.6f} ===\n")
    hdr = "Target              | " + " | ".join(f"{n:>11s}" for n in names) + " |   RMSE"
    print(hdr)
    print("-" * len(hdr))
    for j, col in enumerate(TARGET_COLS):
        ws = " | ".join(f"{w[j, k]:11.3f}" for k in range(len(names)))
        print(f"{col:19s} | {ws} | {rmses[j]:.5f}")

    np.save(MODELS_DIR / "oof_ensemble_v6.npy", mono)
    test_blend = np.zeros((len(test_ids), len(TARGET_COLS)), dtype=np.float32)
    for j, col in enumerate(TARGET_COLS):
        for k, df_sub in enumerate(subs):
            test_blend[:, j] += float(w[j, k]) * df_sub[col].to_numpy(np.float32)
    test_blend = enforce_monotonicity(test_blend)
    out_df = pd.DataFrame(test_blend, columns=TARGET_COLS)
    out_df.insert(0, "ID", test_ids)
    out_path = SUBMISSIONS_DIR / f"sub_ensemble_v6_cv{sc:.5f}.csv"
    out_df.to_csv(out_path, index=False)
    print(f"\nSaved 5-model submission ({len(out_df)} rows) to {out_path}")


if __name__ == "__main__":
    main()
