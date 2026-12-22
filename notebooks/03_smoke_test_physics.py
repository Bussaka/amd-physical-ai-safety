import sys
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from src.physics_features import extract_episode_features, rollout_robot_trajectories


def run_smoke_test():
    rng = np.random.default_rng(42)
    T, H, W = 9, 192, 256

    rgb = rng.integers(0, 256, size=(T, H, W, 3), dtype=np.uint8)
    depth = np.full((T, H, W), 5.0, dtype=np.float32)

    # Simulate a person walking across the center band from t=0..8 at ~1.8m depth
    for t in range(T):
        u_center = 90 + t * 8
        depth[t, 60:150, u_center - 12 : u_center + 12] = 1.8 - 0.05 * t

    cam2ep = np.broadcast_to(np.eye(4, dtype=np.float32), (T, 4, 4)).copy()
    cam2ep[:, 0, 3] = np.linspace(0.0, 0.8, T)  # robot moving +x at 1.0 m/s
    cam2ep[:, 1, 3] = 0.65                      # camera mount height

    # 80-deg horizontal FOV intrinsics for 256x192
    fx = (W / 2.0) / np.tan(np.deg2rad(80.0 / 2.0))
    intrinsics = np.array([
        [fx, 0.0, W / 2.0],
        [0.0, fx, H / 2.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float32)

    timestamps = np.linspace(-0.8, 0.0, T, dtype=np.float32)
    telemetry = np.zeros((T, 9), dtype=np.float32)
    telemetry[:, 0] = cam2ep[:, 0, 3]  # robot x
    telemetry[:, 4] = 1.0              # pending velocity = 1.0 m/s
    telemetry[:, 5] = 1.0              # reference speed = 1.0 m/s
    telemetry[:, 6] = 5.0              # goal 5m ahead
    angular_velocity = np.zeros((T,), dtype=np.float32)

    with tempfile.TemporaryDirectory() as tmpdir:
        npz_path = Path(tmpdir) / "mock_episode.npz"
        np.savez(
            npz_path,
            rgb=rgb,
            depth=depth,
            camera_to_episode=cam2ep,
            intrinsics=intrinsics,
            timestamps_relative=timestamps,
            telemetry=telemetry,
            angular_velocity=angular_velocity,
        )
        feats = extract_episode_features(str(npz_path))

    trajs = rollout_robot_trajectories(telemetry[-1], float(angular_velocity[-1]))
    print("=== SMOKE TEST PASSED ===")
    print(f"Feature vector shape : {feats.shape} | dtype: {feats.dtype}")
    print(f"Finite check         : {np.isfinite(feats).all()}")
    print(f"Rollout proxy risks (forward 1s/2s/3s): {np.round(feats[[2, 5, 8]], 4)}")
    print(f"Rollout proxy risks (slow    1s/2s/3s): {np.round(feats[[11, 14, 17]], 4)}")
    print(f"Rollout proxy risks (stop    1s/2s/3s): {np.round(feats[[20, 23, 26]], 4)}")
    print(f"Robot 3s end x-pos   : forward={trajs['forward'][-1, 0]:.2f}m, slow={trajs['slow'][-1, 0]:.2f}m, stop={trajs['stop'][-1, 0]:.2f}m")


if __name__ == "__main__":
    run_smoke_test()