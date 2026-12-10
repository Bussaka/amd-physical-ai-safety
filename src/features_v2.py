from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from src.train_gbdt import (
    DATA_RAW,
    MODELS_DIR,
    SEED,
    SUBMISSIONS_DIR,
    TARGET_COLS,
    build_estimator,
    competition_score,
    enforce_monotonicity,
    extract_matrix,
)


def load_annotation_targets(
    train_df: pd.DataFrame,
    annotations_dir: Path,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract ground-truth 9-step 3D human positions (N, 27) and mask visibility stats (N, 2)
    centered around the robot's initial frame origin (t=0) for translation invariance.
    """
    n = len(train_df)
    y_traj = np.zeros((n, 27), dtype=np.float32)
    y_vis = np.zeros((n, 2), dtype=np.float32)
    valid_mask = np.zeros(n, dtype=bool)

    data_root = DATA_RAW
    for i, row in train_df.iterrows():
        ep_id = str(row["ID"])
        inp_path = data_root / str(row["sequence_path"])
        ann_path = annotations_dir / f"{ep_id}.npz"
        if not ann_path.exists() or not inp_path.exists():
            continue

        with np.load(inp_path, allow_pickle=False) as d:
            cam_to_ep = d["camera_to_episode"].astype(np.float32)  # (9, 4, 4)

        with np.load(ann_path, allow_pickle=False) as a:
            h_pos = a["human_position_episode"].astype(np.float32)  # (9, 3)
            h_mask = a["human_mask"].astype(np.float32)             # (9, 192, 256)

        # Express human positions relative to robot's final observed pose (t=8) in robot-local XZ plane
        # Robot pose at t=8: position p8, forward unit vector (-Z axis), right unit vector (+X axis)
        p8 = cam_to_ep[8, :3, 3]
        right8 = cam_to_ep[8, :3, 0]
        up8 = cam_to_ep[8, :3, 1]
        fwd8 = -cam_to_ep[8, :3, 2]

        rel_ep = h_pos - p8[None, :]  # (9, 3)
        local_x = rel_ep @ right8     # lateral offset (+ right)
        local_y = rel_ep @ up8        # vertical offset (+ up)
        local_z = rel_ep @ fwd8       # longitudinal distance (+ forward)

        traj_local = np.stack([local_x, local_y, local_z], axis=1)  # (9, 3)
        y_traj[i] = traj_local.reshape(-1)
        y_vis[i, 0] = float(h_mask.mean())
        y_vis[i, 1] = float(h_mask[-1].mean())
        valid_mask[i] = True

    return np.hstack([y_traj, y_vis]), valid_mask


def extract_ego_kinematics(df: pd.DataFrame, data_root: Path) -> np.ndarray:
    """
    Extract final observed robot linear speed (m/s), angular velocity (rad/s),
    and recent acceleration from `camera_to_episode` and `timestamps_relative`.
    Returns shape (N, 4): [v_last, v_prev, accel, omega_last].
    """
    n = len(df)
    ego = np.zeros((n, 4), dtype=np.float32)
    for i, row in df.iterrows():
        inp_path = data_root / str(row["sequence_path"])
        with np.load(inp_path, allow_pickle=False) as d:
            cam = d["camera_to_episode"].astype(np.float32)
            ts = d["timestamps_relative"].astype(np.float32)
            ang = d["angular_velocity"].astype(np.float32)

        dt1 = max(float(ts[8] - ts[7]), 1e-3)
        dt0 = max(float(ts[7] - ts[6]), 1e-3)
        fwd8 = -cam[8, :3, 2]
        fwd7 = -cam[7, :3, 2]

        v_last = float(np.dot(cam[8, :3, 3] - cam[7, :3, 3], fwd8) / dt1)
        v_prev = float(np.dot(cam[7, :3, 3] - cam[6, :3, 3], fwd7) / dt0)
        accel = (v_last - v_prev) / max(0.5 * (dt1 + dt0), 1e-3)
        omega_last = float(ang[8])

        ego[i] = [v_last, v_prev, accel, omega_last]
    return ego


def compute_counterfactual_physics_features(
    pred_ann: np.ndarray,
    ego_kin: np.ndarray,
) -> np.ndarray:
    """
    Given predicted 9-step robot-local human trajectory (N, 27) + visibility (N, 2)
    and ego kinematics (N, 4), simulate exact 1s/2s/3s counterfactual distances,
    Time-to-Closest-Approach (TTCA), and collision geometry for `forward`, `slow`, `stop`.
    """
    n = len(pred_ann)
    traj = pred_ann[:, :27].reshape(n, 9, 3)  # (N, 9, [x_right, y_up, z_fwd])
    vis = pred_ann[:, 27:29]                  # (N, 2)

    p_h8 = traj[:, 8, :]                      # (N, 3) human position at t=8 in robot frame
    p_h5 = traj[:, 5, :]                      # (N, 3) ~0.3s-0.5s earlier
    p_h2 = traj[:, 2, :]

    # Human velocity & acceleration in robot frame (assuming ~0.1s per step -> 0.3s per 3 steps)
    v_h_recent = (p_h8 - p_h5) / 0.30         # (N, 3)
    v_h_early = (p_h5 - p_h2) / 0.30          # (N, 3)
    a_h = (v_h_recent - v_h_early) / 0.30     # (N, 3)

    dist_t8 = np.linalg.norm(p_h8[:, [0, 2]], axis=1)
    bearing_t8 = np.arctan2(p_h8[:, 0], np.maximum(p_h8[:, 2], 1e-3))
    speed_h = np.linalg.norm(v_h_recent[:, [0, 2]], axis=1)
    closing_rate_t8 = -np.sum(p_h8[:, [0, 2]] * v_h_recent[:, [0, 2]], axis=1) / np.maximum(dist_t8, 1e-3)

    # Continuous-time Closest Point of Approach (CPA) under constant velocity
    rel_p = p_h8[:, [0, 2]]
    rel_v = v_h_recent[:, [0, 2]]
    v_sq = np.sum(rel_v ** 2, axis=1) + 1e-5
    t_cpa = np.clip(-np.sum(rel_p * rel_v, axis=1) / v_sq, 0.0, 4.0)
    d_cpa = np.linalg.norm(rel_p + rel_v * t_cpa[:, None], axis=1)

    v_ego = np.clip(ego_kin[:, 0], 0.0, 2.5)
    omega_ego = ego_kin[:, 3]

    feats = [
        p_h8,                         # 3
        v_h_recent,                   # 3
        a_h,                          # 3
        vis,                          # 2
        ego_kin,                      # 4
        dist_t8[:, None],             # 1
        bearing_t8[:, None],          # 1
        speed_h[:, None],             # 1
        closing_rate_t8[:, None],     # 1
        t_cpa[:, None],               # 1
        d_cpa[:, None],               # 1
    ]

    # Counterfactual action rollouts over 1s, 2s, 3s (10 sub-steps per second)
    # Actions: forward (1.0x speed), slow (0.5x speed), stop (brake to 0 in 0.6s)
    dt = 0.1
    for action_mode in ("forward", "slow", "stop"):
        rx = np.zeros(n, dtype=np.float32)
        rz = np.zeros(n, dtype=np.float32)
        ryaw = np.zeros(n, dtype=np.float32)
        min_d_running = dist_t8.copy()

        for step in range(1, 31):
            t = step * dt
            if action_mode == "forward":
                v_cur = np.maximum(v_ego, 0.6)
                w_cur = omega_ego
            elif action_mode == "slow":
                v_cur = 0.5 * np.maximum(v_ego, 0.6)
                w_cur = 0.7 * omega_ego
            else:  # stop
                v_cur = np.maximum(v_ego * max(0.0, 1.0 - t / 0.6), 0.0)
                w_cur = omega_ego * max(0.0, 1.0 - t / 0.6)

            ryaw += w_cur * dt
            rx += v_cur * np.sin(ryaw) * dt
            rz += v_cur * np.cos(ryaw) * dt

            hx = p_h8[:, 0] + v_h_recent[:, 0] * t
            hz = p_h8[:, 2] + v_h_recent[:, 2] * t
            d_step = np.sqrt((hx - rx) ** 2 + (hz - rz) ** 2)
            min_d_running = np.minimum(min_d_running, d_step)

            if step in (10, 20, 30):
                # Record both instantaneous distance and minimum distance up to horizon (1s, 2s, 3s)
                feats.append(d_step[:, None])
                feats.append(min_d_running[:, None])
                feats.append((min_d_running < 1.0).astype(np.float32)[:, None])

    return np.hstack(feats).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv", type=Path, default=DATA_RAW / "Train.csv")
    parser.add_argument("--folds_csv", type=Path, default=DATA_RAW / "train_folds.csv")
    parser.add_argument("--test_csv", type=Path, default=DATA_RAW / "Test.csv")
    parser.add_argument("--annotations_dir", type=Path, default=DATA_RAW / "TrainInputs" / "annotations")
    parser.add_argument("--tag", type=str, default="phys_v2")
    args = parser.parse_args()

    train_df = pd.read_csv(args.train_csv)
    folds_df = pd.read_csv(args.folds_csv)
    merged = train_df.merge(folds_df[["ID", "fold"]], on="ID", how="left")
    y = merged[TARGET_COLS].to_numpy(dtype=np.float32)
    folds = merged["fold"].to_numpy()

    # Load or extract base 197 features
    X_train_base = extract_matrix(merged, args.train_csv.parent, MODELS_DIR / "X_train_baseline_et.npy")
    test_df = pd.read_csv(args.test_csv)
    X_test_base = extract_matrix(test_df, args.test_csv.parent, MODELS_DIR / "X_test_baseline_et.npy")

    # Stage A: 9-Fold OOF Distillation of 3D Human Trajectory & Mask Visibility
    y_ann, valid_mask = load_annotation_targets(merged, args.annotations_dir)
    print(f"Loaded ground-truth 3D trajectory annotations for {valid_mask.sum()}/{len(merged)} episodes.")

    oof_ann = np.zeros_like(y_ann)
    test_ann_folds = []

    for f in sorted(np.unique(folds)):
        tr = (folds != f) & valid_mask
        va = folds == f
        distiller = ExtraTreesRegressor(
            n_estimators=300,
            max_features=0.5,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=SEED + int(f),
        )
        distiller.fit(X_train_base[tr], y_ann[tr])
        oof_ann[va] = distiller.predict(X_train_base[va])
        test_ann_folds.append(distiller.predict(X_test_base))

    test_ann = np.mean(test_ann_folds, axis=0)

    # Stage B: Compute Counterfactual Action Rollouts & Physics Features
    ego_train = extract_ego_kinematics(merged, args.train_csv.parent)
    ego_test = extract_ego_kinematics(test_df, args.test_csv.parent)

    X_train_phys = compute_counterfactual_physics_features(oof_ann, ego_train)
    X_test_phys = compute_counterfactual_physics_features(test_ann, ego_test)

    X_train_v2 = np.hstack([X_train_base, X_train_phys])
    X_test_v2 = np.hstack([X_test_base, X_test_phys])
    np.save(MODELS_DIR / f"X_train_{args.tag}.npy", X_train_v2)
    np.save(MODELS_DIR / f"X_test_{args.tag}.npy", X_test_v2)
    print(f"Built {args.tag} feature matrix: Train {X_train_v2.shape}, Test {X_test_v2.shape}")

    # Train 9-fold ET and HGB on the 245-feature v2 matrix and blend them OOF
    oofs = {}
    subs = {}
    for mtype in ("et", "hgb"):
        oof_m = np.zeros_like(y)
        fold_models = []
        for f in sorted(np.unique(folds)):
            tr = folds != f
            va = folds == f
            est = build_estimator(mtype, SEED + int(f))
            est.fit(X_train_v2[tr], y[tr])
            oof_m[va] = est.predict(X_train_v2[va])
            fold_models.append(est)

        mono_oof = enforce_monotonicity(oof_m)
        score, col_rmses = competition_score(y, mono_oof)
        print(f"\n=== 9-FOLD CV ({args.tag} - {mtype.upper()}) ===")
        print(f"Monotonic OOF Score : {score:.6f}")
        for col, r in zip(TARGET_COLS, col_rmses):
            print(f"  {col:18s}: RMSE = {r:.5f}")

        np.save(MODELS_DIR / f"oof_{args.tag}_{mtype}.npy", mono_oof)
        oofs[mtype] = mono_oof

        test_pred = enforce_monotonicity(np.mean([m.predict(X_test_v2) for m in fold_models], axis=0))
        subs[mtype] = test_pred

    # Blend v2 ET + v2 HGB (65% ET / 35% HGB)
    blend_oof = enforce_monotonicity(0.65 * oofs["et"] + 0.35 * oofs["hgb"])
    blend_score, blend_rmses = competition_score(y, blend_oof)
    print(f"\n=== 9-FOLD CV ({args.tag} - BLEND 0.65 ET + 0.35 HGB) ===")
    print(f"Monotonic OOF Score : {blend_score:.6f}")
    for col, r in zip(TARGET_COLS, blend_rmses):
        print(f"  {col:18s}: RMSE = {r:.5f}")

    np.save(MODELS_DIR / f"oof_{args.tag}_blend.npy", blend_oof)
    blend_test = enforce_monotonicity(0.65 * subs["et"] + 0.35 * subs["hgb"])
    sub_df = pd.DataFrame(blend_test, columns=TARGET_COLS)
    sub_df.insert(0, "ID", test_df["ID"].to_numpy())
    sub_path = SUBMISSIONS_DIR / f"sub_{args.tag}_blend_cv{blend_score:.5f}.csv"
    sub_df.to_csv(sub_path, index=False)
    print(f"\nSaved verified submission ({len(sub_df)} rows) to {sub_path}")


if __name__ == "__main__":
    main()