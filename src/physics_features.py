import numpy as np

def rollout_robot_trajectories(telemetry_last: np.ndarray, ang_vel_last: float) ->dict[str, np.ndarray]:
    """
    Exact deterministic 30-tick (3.0s @ 10Hz) robot ground-plane (x, z) rollout for 'foward' (1.0x), 'slow' (0.35x), and 'stop' (0.0x), matching fast_labels.py.
    """
    rx, _, rz, yaw, v_pending, v_ref, gx_rel, _, gz_rel = telemetry_last
    dt = 0.1

    # convert goal from current robot frame to episode (x, z)
    fwd_x, fwd_z = np.cos(yaw), -np.sin(yaw)
    side_x, side_z = -fwd_z, fwd_x
    goal_x = rx = gx_rel * fwd_x + gz_rel * side_x
    goal_z = rz = gx_rel * fwd_z + gz_rel * side_z

    trajectories = {}
    for name, factor in (("foward", 1.0), ("slow", 0.35), ("stop", 0.0 )):
        x, z, heading = float(rx), float(rz), float(yaw)
        pts = np.zeros((30, 2), dtype=np.float32)
        done = False
        for tick in range(30):
            if not done:
                v = v_pending if tick == 0 else v_ref * factor
                w = ang_vel_last if tick == 0 else 0.0
                x += v * np.cos(heading) * dt
                z += v * -np.sin(heading) * dt
                heading += w * dt
                if np.hypot(x - goal_x, z - goal_z) < 0.25:
                    done = True
            pts[tick] = [x, z]
        trajectories[name] = pts
    return trajectories
def extract_episode_features(npz_path: str) -> np.ndarray:
    """
    Extracts geometry-aware 3D episode-frame features, dynamic foreground motion, telemetry dynamics, and deterministic action-rollout interaction features.
    """
    with np.load(npz_path, allow_pickle=False) as z:
        rgb =z["rgb"].astype(np.float32) / 255.0          # (9, 192, 256, 3)
        depth = z["depth"].astype(np.float32)              # (9, 192, 256)
        cam2ep = z["camera_to_episode"].astype(np.float32) # (9, 4, 4)
        K = z["intrinsics"].astype(np.float32)             # (3, 3)
        telem = z["telemetry"].astype(np.float32)          # (9, 9)
        ang_vel = z["angular_velocity"].astype(np.float32) # (9,)

    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    H, W = depth.shape[1], depth.shape[2]

    # Subsample 2x spatially (96 x 128) for fast, dense 3D back-projection
    stride = 2
    u_grid, v_grid = np.meshgrid(
        np.arange(0, W, stride, dtype=np.float32),
        np.arange(0, H, stride, dtype=np.float32),
    )

    frame_centroids = []
    frame_spreads = []
    near_counts = []

    # Back-project each frame into stationary Episode Frame
    bg_depth = np.median(depth[:, ::stride, ::stride], axis=0)

    for t in range(9):
        d = depth[t, ::stride, ::stride]
        valid = (d > 0.08) & (d <= 7.8)
        # Dynamic foreground pixels differing from temporal median depth by > 0.15m
        dyn = valid & (np.abs(d - bg_depth) > 0.15)

        if dyn.sum() >= 10:
            sel = dyn
        elif valid.sum() >= 10:
            sel = valid
        else:
            frame_centroids.append(np.zeros(3, dtype=np.float32))
            frame_spreads.append(np.zeros(3, dtype=np.float32))
            near_counts.append(0.0)
            continue

        ds = d[sel]
        us = u_grid[sel]
        vs = v_grid[sel]

        xc = (us - cx) * ds / fx
        yc = -(vs - cy) * ds / fy
        zc = -ds
        ones = np.ones_like(ds)
        pts_cam = np.stack([xc, yc, zc, ones], axis=0)  # (4, N)
        pts_ep = (cam2ep[t] @ pts_cam)[:3].T            # (N, 3)

        # Filter to human torso/head elevation band relative to robot floor y
        robot_y = telem[t, 1]
        person_band = (pts_ep[:, 1] > robot_y + 0.25) & (pts_ep[:, 1] < robot_y + 1.85)
        if person_band.sum() >= 5:
            pts_ep = pts_ep[person_band]

        frame_centroids.append(np.median(pts_ep, axis=0))
        frame_spreads.append(np.std(pts_ep, axis=0))
        near_counts.append(float((ds < 2.5).mean()))

    centroids = np.stack(frame_centroids)  # (9, 3)
    spreads = np.stack(frame_spreads)      # (9, 3)

    # Estimate human ground-plane (x, z) position & velocity over last 0.4s (frames 4..8)
    h_pos_now = centroids[-1, [0, 2]]
    h_vel = (centroids[-1, [0, 2]] - centroids[4, [0, 2]]) / 0.4

    # Analytical rollout clearances for forward, slow, stop at 1s (0..9), 2s (0..19), 3s (0..29)
    trajs = rollout_robot_trajectories(telem[-1], float(ang_vel[-1]))
    future_t = np.arange(1, 31, dtype=np.float32)[:, None] * 0.1
    h_future = h_pos_now[None, :] + future_t * h_vel[None, :]  # (30, 2)

    rollout_feats = []
    for action in ("forward", "slow", "stop"):
        dists = np.linalg.norm(trajs[action] - h_future, axis=1) - 0.55
        for horizon_ticks in (10, 20, 30):
            min_c = float(dists[:horizon_ticks].min())
            end_c = float(dists[horizon_ticks - 1])
            prob_proxy = float(1.0 / (1.0 + np.exp((min_c - 0.20) / 0.15)))
            rollout_feats.extend([min_c, end_c, prob_proxy])

    # Spatial depth quantiles on final frame (3x4 grid)
    d_last = depth[-1]
    grid_stats = []
    for r in range(3):
        for c in range(4):
            patch = d_last[r * 64 : (r + 1) * 64, c * 64 : (c + 1) * 64]
            valid_p = patch[(patch > 0.03) & (patch <= 8.0)]
            if len(valid_p) > 0:
                grid_stats.extend(np.quantile(valid_p, [0.05, 0.25, 0.50]).tolist())
            else:
                grid_stats.extend([8.0, 8.0, 8.0])

    feats = np.concatenate([
        np.array(rollout_feats, dtype=np.float32),
        h_pos_now,
        h_vel,
        np.array([np.linalg.norm(h_vel)], dtype=np.float32),
        centroids.ravel(),
        spreads[-1],
        np.array(near_counts, dtype=np.float32),
        telem.ravel(),
        ang_vel.ravel(),
        np.array(grid_stats, dtype=np.float32),
    ])
    return np.nan_to_num(feats, nan=0.0, posinf=8.0, neginf=-8.0).astype(np.float32)