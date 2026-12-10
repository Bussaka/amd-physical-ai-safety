from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.train_gbdt import TARGET_COLS

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def backproject_episode_xyz(
    depth: np.ndarray,
    intrinsics: np.ndarray,
    camera_to_episode: np.ndarray,
) -> np.ndarray:
    """Back-project (T, H, W) depth maps into (T, 3, H, W) 3D episode coordinates."""
    T, H, W = depth.shape
    fx, fy = float(intrinsics[0, 0]), float(intrinsics[1, 1])
    cx, cy = float(intrinsics[0, 2]), float(intrinsics[1, 2])

    u = np.arange(W, dtype=np.float32)[None, :]
    v = np.arange(H, dtype=np.float32)[:, None]

    ray_x = (u - cx) / max(fx, 1e-6)
    ray_y = (v - cy) / max(fy, 1e-6)

    d = np.clip(np.nan_to_num(depth, nan=0.0, posinf=10.0, neginf=0.0), 0.0, 10.0)
    x_cam = d * ray_x[None, :, :]
    y_cam = -d * ray_y[None, :, :]
    z_cam = -d

    ones = np.ones((T, H * W), dtype=np.float32)
    pts_cam = np.stack(
        [x_cam.reshape(T, -1), y_cam.reshape(T, -1), z_cam.reshape(T, -1), ones],
        axis=1,
    )
    pts_ep = np.einsum("tij,tjn->tin", camera_to_episode, pts_cam)[:, :3, :]
    return pts_ep.reshape(T, 3, H, W).astype(np.float32)


class PhysicalAISafetyDataset(Dataset):
    """
    Loads episodes via `sequence_path` relative to `data_root` (e.g. `data/raw`),
    plus optional auxiliary ground-truth (`human_mask`, `human_position_episode`)
    from `annotations_dir/<ID>.npz`.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        data_root: str | Path,
        annotations_dir: Optional[str | Path] = None,
        is_train: bool = True,
        augment_flip: bool = True,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.data_root = Path(data_root)
        self.annotations_dir = Path(annotations_dir) if annotations_dir is not None else None
        self.is_train = is_train
        self.augment_flip = is_train and augment_flip

        self.episode_ids = self.df["ID"].astype(str).tolist()
        self.seq_paths = self.df["sequence_path"].astype(str).tolist()
        if all(c in self.df.columns for c in TARGET_COLS):
            self.targets = self.df[TARGET_COLS].to_numpy(dtype=np.float32)
        else:
            self.targets = None

    def __len__(self) -> int:
        return len(self.episode_ids)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor | str]:
        ep_id = self.episode_ids[idx]
        inp_path = self.data_root / self.seq_paths[idx]

        with np.load(inp_path, allow_pickle=False) as d:
            rgb = d["rgb"].astype(np.float32) / 255.0             # (9, 192, 256, 3)
            depth = d["depth"].astype(np.float32)                 # (9, 192, 256)
            cam_to_ep = d["camera_to_episode"].astype(np.float32) # (9, 4, 4)
            intrinsics = d["intrinsics"].astype(np.float32)       # (3, 3)
            ts_rel = d["timestamps_relative"].astype(np.float32)  # (9,)
            telemetry = d["telemetry"].astype(np.float32)         # (9, 9)
            ang_vel = d["angular_velocity"].astype(np.float32)    # (9,)

        rgb_norm = np.transpose((rgb - IMAGENET_MEAN) / IMAGENET_STD, (0, 3, 1, 2))
        depth_clean = np.clip(np.nan_to_num(depth, nan=0.0, posinf=10.0, neginf=0.0), 0.0, 10.0)
        depth_norm = (depth_clean / 5.0 - 1.0)[:, None, :, :]

        xyz_ep = backproject_episode_xyz(depth_clean, intrinsics, cam_to_ep)
        origin = cam_to_ep[0, :3, 3][None, :, None, None]
        xyz_centered = np.clip((xyz_ep - origin) / 5.0, -3.0, 3.0)

        frames = np.concatenate([rgb_norm, depth_norm, xyz_centered], axis=1).astype(np.float32)

        rel_robot_pos = cam_to_ep[:, :3, 3] - cam_to_ep[0, :3, 3][None, :]
        robot_fwd_xy = -cam_to_ep[:, :2, 2]
        kinematics = np.concatenate(
            [
                np.nan_to_num(telemetry, nan=0.0),
                np.nan_to_num(ang_vel[:, None], nan=0.0),
                ts_rel[:, None],
                rel_robot_pos,
                robot_fwd_xy,
            ],
            axis=1,
        ).astype(np.float32)

        has_ann = False
        human_mask = np.zeros((9, 1, 192, 256), dtype=np.float32)
        human_pos = np.zeros((9, 3), dtype=np.float32)

        if self.annotations_dir is not None:
            ann_path = self.annotations_dir / f"{ep_id}.npz"
            if ann_path.exists():
                has_ann = True
                with np.load(ann_path, allow_pickle=False) as a:
                    human_mask = a["human_mask"].astype(np.float32)[:, None, :, :]
                    human_pos = (a["human_position_episode"].astype(np.float32) - cam_to_ep[0, :3, 3][None, :]) / 5.0

        if self.augment_flip and np.random.rand() < 0.5:
            frames = frames[:, :, :, ::-1].copy()
            human_mask = human_mask[:, :, :, ::-1].copy()
            kinematics[:, 9] = -kinematics[:, 9]

        sample: Dict[str, torch.Tensor | str] = {
            "ID": ep_id,
            "frames": torch.from_numpy(frames),
            "kinematics": torch.from_numpy(kinematics),
            "has_ann": torch.tensor(float(has_ann), dtype=torch.float32),
            "human_mask": torch.from_numpy(human_mask),
            "human_pos": torch.from_numpy(human_pos),
        }
        if self.targets is not None:
            sample["target"] = torch.from_numpy(self.targets[idx])
        return sample