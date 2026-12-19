"""Semi-supervised segmentation trainers (Mean Teacher & UniMatch) with weighted pseudo-labels."""

import copy
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


def weighted_bce_dice_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute per-sample weighted BCE + Dice loss."""
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none").mean(dim=(1, 2, 3))
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum(dim=(1, 2, 3))
    denom = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
    dice = 1.0 - (2.0 * inter + 1e-6) / (denom + 1e-6)
    loss = 0.5 * bce + 0.5 * dice
    if weights is not None:
        return (loss * weights).sum() / (weights.sum() + 1e-6)
    return loss.mean()


def update_ema(student: nn.Module, teacher: nn.Module, alpha: float = 0.99) -> None:
    """Exponential moving average update for Mean Teacher."""
    with torch.no_grad():
        for s_param, t_param in zip(student.parameters(), teacher.parameters()):
            t_param.data.mul_(alpha).add_(s_param.data, alpha=1.0 - alpha)


def strong_augment_batch(images: torch.Tensor) -> torch.Tensor:
    """Lightweight GPU-friendly strong augmentation (brightness/contrast jitter + Gaussian noise)."""
    b = images.shape[0]
    scale = 1.0 + 0.2 * (2.0 * torch.rand(b, 1, 1, 1, device=images.device) - 1.0)
    noise = 0.05 * torch.randn_like(images)
    return images * scale + noise


class MeanTeacherTrainer:
    """Mean Teacher SSL with optional artifact-aware SAM pseudo-label weighting."""

    def __init__(
        self,
        student: nn.Module,
        lr: float = 1e-3,
        ema_alpha: float = 0.99,
        unsup_weight: float = 1.0,
    ) -> None:
        self.student = student
        self.teacher = copy.deepcopy(student)
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.optimizer = torch.optim.AdamW(self.student.parameters(), lr=lr, weight_decay=1e-4)
        self.ema_alpha = ema_alpha
        self.unsup_weight = unsup_weight

    def train_step(
        self,
        x_sup: torch.Tensor,
        y_sup: torch.Tensor,
        x_unsup: torch.Tensor,
        pseudo_sam: torch.Tensor,
        sample_weights: torch.Tensor,
    ) -> Dict[str, float]:
        self.student.train()
        self.teacher.eval()

        loss_sup = weighted_bce_dice_loss(self.student(x_sup), y_sup)

        with torch.no_grad():
            teacher_probs = torch.sigmoid(self.teacher(x_unsup))
        student_logits_u = self.student(strong_augment_batch(x_unsup))

        loss_cons = weighted_bce_dice_loss(student_logits_u, (teacher_probs >= 0.5).float(), sample_weights)
        loss_sam = weighted_bce_dice_loss(student_logits_u, pseudo_sam, sample_weights)
        loss = loss_sup + self.unsup_weight * (0.5 * loss_cons + 0.5 * loss_sam)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        update_ema(self.student, self.teacher, alpha=self.ema_alpha)
        return {"loss": float(loss.item()), "loss_sup": float(loss_sup.item())}


class UniMatchTrainer:
    """UniMatch-style dual-strong-perturbation SSL with artifact-aware pseudo-label weighting."""

    def __init__(
        self,
        student: nn.Module,
        lr: float = 1e-3,
        unsup_weight: float = 1.0,
    ) -> None:
        self.student = student
        self.optimizer = torch.optim.AdamW(self.student.parameters(), lr=lr, weight_decay=1e-4)
        self.unsup_weight = unsup_weight

    def train_step(
        self,
        x_sup: torch.Tensor,
        y_sup: torch.Tensor,
        x_unsup: torch.Tensor,
        pseudo_sam: torch.Tensor,
        sample_weights: torch.Tensor,
    ) -> Dict[str, float]:
        self.student.train()
        loss_sup = weighted_bce_dice_loss(self.student(x_sup), y_sup)

        with torch.no_grad():
            weak_probs = torch.sigmoid(self.student(x_unsup))
            weak_mask = (weak_probs >= 0.5).float()

        logits_s1 = self.student(strong_augment_batch(x_unsup))
        logits_s2 = self.student(strong_augment_batch(x_unsup))
        loss_u = 0.5 * (
            weighted_bce_dice_loss(logits_s1, weak_mask, sample_weights)
            + weighted_bce_dice_loss(logits_s2, weak_mask, sample_weights)
        )
        loss_sam = weighted_bce_dice_loss(logits_s1, pseudo_sam, sample_weights)
        loss = loss_sup + self.unsup_weight * (0.5 * loss_u + 0.5 * loss_sam)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return {"loss": float(loss.item()), "loss_sup": float(loss_sup.item())}
