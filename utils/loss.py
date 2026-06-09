"""
Loss Functions for Disentangled Segmentation
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.loss import _Loss
from monai.utils import LossReduction
from monai.losses import DiceLoss


class DiceBCELoss(_Loss):
    """Combined Dice and BCE loss for segmentation"""
    def __init__(self, w_dice=0.5, w_bce=0.5, reduction=LossReduction.MEAN):
        super().__init__(reduction=LossReduction(reduction).value)
        self.w_dice = w_dice
        self.w_bce = w_bce
        self.dice_loss = DiceLoss(
            softmax=True,
            smooth_nr=0.01,
            smooth_dr=0.01,
            include_background=True,
            batch=True,
            squared_pred=True
        )
        self.bce_loss = nn.BCEWithLogitsLoss()

    def forward(self, pred, label):
        return self.dice_loss(pred, label) * self.w_dice + \
               self.bce_loss(pred, label) * self.w_bce


class CodebookLoss(nn.Module):
    """Loss for codebook learning"""
    def __init__(self, lambda_commit=0.25, lambda_recon=0.1):
        super().__init__()
        self.lambda_commit = lambda_commit
        self.lambda_recon = lambda_recon

    def forward(self, commitment_loss, embedding_loss, recon=None, recon_target=None):
        total_loss = self.lambda_commit * commitment_loss

        if recon is not None and recon_target is not None:
            recon_loss = F.l1_loss(recon, recon_target)
            total_loss += self.lambda_recon * recon_loss

        return total_loss


class DisentangledSegLoss(_Loss):
    """
    Combined loss for disentangled segmentation.

    Components:
    - Segmentation loss (Dice + BCE)
    - Codebook loss (commitment + reconstruction)
    - Auxiliary global branch loss
    """
    def __init__(self, cfg, reduction=LossReduction.MEAN):
        super().__init__(reduction=LossReduction(reduction).value)
        self.cfg = cfg
        self.seg_loss = DiceBCELoss()
        self.codebook_loss = CodebookLoss()

    def forward(self, pred, label, codebook_losses=None, out_global=None):
        # Main segmentation loss
        total_loss = self.seg_loss(pred, label)

        # Codebook loss
        if codebook_losses is not None:
            commitment_loss, embedding_loss, recon, recon_target = codebook_losses
            cb_loss = self.codebook_loss(commitment_loss, embedding_loss, recon, recon_target)
            total_loss += cb_loss

        # Auxiliary loss for global branch
        if out_global is not None:
            aux_loss = self.seg_loss(out_global, label)
            total_loss += 0.2 * aux_loss

        return total_loss
