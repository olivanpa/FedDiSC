"""
Evaluation metrics
"""
import torch
from monai.metrics import DiceMetric


def compute_dice_scores(pred, target, num_classes):
    """
    Compute Dice scores for segmentation evaluation.

    Args:
        pred: Predicted segmentation [B, C, H, W, D]
        target: Ground truth [B, C, H, W, D]
        num_classes: Number of classes

    Returns:
        dice_scores: Per-class Dice scores
    """
    dice_metric = DiceMetric(reduction="mean")
    dice_scores = []

    for c in range(num_classes):
        pred_c = pred[:, c:c+1]
        target_c = target[:, c:c+1]
        dice = dice_metric(pred_c, target_c)
        dice_scores.append(dice.item())
        dice_metric.reset()

    return dice_scores


def get_dice_metric(num_classes):
    """Create Dice metric instances for each class"""
    return [DiceMetric(reduction="mean") for _ in range(num_classes)]
