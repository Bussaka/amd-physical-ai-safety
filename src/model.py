from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, s: int = 1, p: int = 1) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResBlock(nn.Module):
    def __init__(self, ch: int) -> None:
        super().__init__()
        self.conv1 = ConvBNAct(ch, ch, 3, 1, 1)
        self.conv2 = nn.Sequential(
            nn.Conv2d(ch, ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(ch),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.conv2(self.conv1(x)))


class GeometricRGBDNet(nn.Module):
    """
    Multi-task 3D-aware Spatio-Temporal Network predicting the 9 continuous risk scores
    (`risk_forward_1s..3s`, `risk_slow_1s..3s`, `risk_stop_1s..3s`), supervised jointly
    with pixel-level `human_mask` segmentation and 3D `human_position_episode`.
    """

    def __init__(self, in_channels: int = 7, kin_dim: int = 16, hidden_dim: int = 192) -> None:
        super().__init__()
        self.stage1 = nn.Sequential(ConvBNAct(in_channels, 32, 3, 2, 1), ResBlock(32))
        self.stage2 = nn.Sequential(ConvBNAct(32, 64, 3, 2, 1), ResBlock(64))
        self.stage3 = nn.Sequential(ConvBNAct(64, 128, 3, 2, 1), ResBlock(128))
        self.stage4 = nn.Sequential(ConvBNAct(128, 192, 3, 2, 1), ResBlock(192))

        self.lat4 = nn.Conv2d(192, 64, kernel_size=1)
        self.lat3 = nn.Conv2d(128, 64, kernel_size=1)
        self.lat2 = nn.Conv2d(64, 64, kernel_size=1)
        self.seg_head = nn.Sequential(
            ConvBNAct(64, 32, 3, 1, 1),
            nn.Conv2d(32, 1, kernel_size=1),
        )

        frame_in_dim = 192 + 6 + 1 + kin_dim
        self.frame_proj = nn.Sequential(
            nn.Linear(frame_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(0.15),
        )

        self.temporal_gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim // 2,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.15,
        )

        self.pos_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 3),
        )

        cls_in_dim = hidden_dim * 3 + 6
        self.reg_head = nn.Sequential(
            nn.Linear(cls_in_dim, 192),
            nn.LayerNorm(192),
            nn.SiLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(192, 9),
        )

    def forward(self, frames: torch.Tensor, kinematics: torch.Tensor) -> Dict[str, torch.Tensor]:
        B, T, C, H, W = frames.shape
        x = frames.view(B * T, C, H, W)

        f1 = self.stage1(x)
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)
        f4 = self.stage4(f3)

        p4 = self.lat4(f4)
        p3 = self.lat3(f3) + F.interpolate(p4, size=f3.shape[-2:], mode="bilinear", align_corners=False)
        p2 = self.lat2(f2) + F.interpolate(p3, size=f2.shape[-2:], mode="bilinear", align_corners=False)

        mask_low = self.seg_head(p2)
        mask_logits = F.interpolate(mask_low, size=(H, W), mode="bilinear", align_corners=False)

        probs = torch.sigmoid(mask_low)
        xyz_low = F.adaptive_avg_pool2d(x[:, 4:7], output_size=p2.shape[-2:])

        weight_sum = probs.sum(dim=(2, 3)) + 1e-4
        mask_area = probs.mean(dim=(2, 3))
        xyz_mean = (xyz_low * probs).sum(dim=(2, 3)) / weight_sum
        xyz_var = (((xyz_low - xyz_mean[:, :, None, None]) ** 2) * probs).sum(dim=(2, 3)) / weight_sum
        xyz_std = torch.sqrt(xyz_var + 1e-5)

        vis_global = F.adaptive_avg_pool2d(f4, 1).flatten(1)
        frame_feat = torch.cat([vis_global, xyz_mean, xyz_std, mask_area, kinematics.view(B * T, -1)], dim=1)
        seq_in = self.frame_proj(frame_feat).view(B, T, -1)

        seq_out, _ = self.temporal_gru(seq_in)
        pred_human_pos = self.pos_head(seq_out)

        pos_last = pred_human_pos[:, -1, :]
        pos_vel = pred_human_pos[:, -1, :] - pred_human_pos[:, 0, :]

        temporal_summary = torch.cat(
            [
                seq_out[:, -1, :],
                seq_out.mean(dim=1),
                seq_out.max(dim=1).values,
                pos_last,
                pos_vel,
            ],
            dim=1,
        )
        logits = self.reg_head(temporal_summary)

        return {
            "logits": logits,
            "preds": torch.sigmoid(logits),
            "mask_logits": mask_logits.view(B, T, 1, H, W),
            "pred_human_pos": pred_human_pos,
        }


def compute_multitask_loss(
    outputs: Dict[str, torch.Tensor],
    batch: Dict[str, torch.Tensor],
    mask_weight: float = 0.25,
    pos_weight: float = 0.40,
) -> Dict[str, torch.Tensor]:
    """
    Column-wise RMSE loss aligned directly with the competition metric + BCE/Dice mask
    supervision + SmoothL1 3D trajectory supervision.
    """
    target = batch["target"]
    preds = outputs["preds"]
    col_rmse = torch.sqrt(torch.mean((preds - target) ** 2, dim=0) + 1e-8)
    primary_loss = col_rmse.mean()

    has_ann = batch["has_ann"].view(-1, 1, 1, 1, 1)
    if has_ann.sum() > 0:
        pred_mask = outputs["mask_logits"]
        gt_mask = batch["human_mask"]

        bce_map = F.binary_cross_entropy_with_logits(pred_mask, gt_mask, reduction="none")
        mask_bce = (bce_map * has_ann).sum() / (has_ann.sum() * gt_mask[0].numel() + 1e-6)

        probs = torch.sigmoid(pred_mask)
        inter = (probs * gt_mask * has_ann).sum(dim=(1, 2, 3, 4))
        denom = ((probs + gt_mask) * has_ann).sum(dim=(1, 2, 3, 4)) + 1e-5
        mask_dice = ((1.0 - (2.0 * inter + 1e-5) / denom) * batch["has_ann"]).sum() / (batch["has_ann"].sum() + 1e-6)
        mask_loss = 0.5 * mask_bce + 0.5 * mask_dice

        has_ann_1d = batch["has_ann"].view(-1, 1, 1)
        pos_err = F.smooth_l1_loss(outputs["pred_human_pos"], batch["human_pos"], reduction="none")
        pos_loss = (pos_err * has_ann_1d).sum() / (has_ann_1d.sum() * 27.0 + 1e-6)
    else:
        mask_loss = torch.zeros_like(primary_loss)
        pos_loss = torch.zeros_like(primary_loss)

    total = primary_loss + mask_weight * mask_loss + pos_weight * pos_loss
    return {
        "total": total,
        "primary": primary_loss.detach(),
        "mask": mask_loss.detach(),
        "pos": pos_loss.detach(),
    }