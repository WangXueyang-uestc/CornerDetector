"""
损失函数模块
参考 BoxDreamer 的损失函数实现
"""
import torch
import torch.nn as nn


class FocalLoss(nn.Module):
    """
    Focal Loss for keypoints detection as described in CornerNet paper.
    参考 BoxDreamer 的 FocalLoss 实现
    """
    def __init__(self, alpha=2.0, beta=4.0):
        """
        Args:
            alpha (float): Controls the contribution of easy negatives.
            beta (float): Controls the penalty for false positives near positives.
        """
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.beta = beta

    def forward(self, pred, gt):
        """
        Args:
            pred (torch.Tensor): Predicted heatmaps of shape (B, C, H, W), 值域[-1, 1]
            gt (torch.Tensor): Ground truth heatmaps of shape (B, C, H, W), 值域[-1, 1]
        Returns:
            torch.Tensor: Scalar focal loss value.
        """
        # 将输入从[-1, 1]归一化到[0, 1]
        pred = (pred + 1) / 2
        gt = (gt + 1) / 2
        
        # 确保数值稳定性
        pred = torch.clamp(pred, min=1e-4, max=1 - 1e-4)

        # 正样本focal loss
        # 使用阈值判断正样本（高斯热图的最大值可能不是精确的1.0）
        pos_mask = (gt > 0.5)  # 正样本位置mask（阈值可调）
        pos_loss = torch.pow(1 - pred, self.alpha) * torch.log(pred + 1e-9)
        pos_loss = pos_loss * pos_mask

        # 负样本focal loss
        neg_mask = ~pos_mask  # 负样本位置mask
        neg_weights = torch.pow(1 - gt, self.beta)  # 正样本周围的权重衰减
        
        neg_loss = torch.pow(pred, self.alpha) * torch.log((1 - pred) + 1e-9)
        neg_loss = neg_loss * neg_mask * neg_weights

        # 合并正负样本损失
        num_pos = pos_mask.sum()
        pos_loss_sum = pos_loss.sum()
        neg_loss_sum = neg_loss.sum()

        if num_pos > 0:
            loss = -(pos_loss_sum + neg_loss_sum) / num_pos
        else:
            loss = -neg_loss_sum
        
        return loss


class HeatmapLoss(nn.Module):
    """热图损失函数，支持MSE和Focal Loss的组合"""
    
    def __init__(self, loss_type='focal', focal_alpha=2.0, focal_beta=4.0, mse_weight=0.0):
        """
        Args:
            loss_type: 'mse', 'focal', 或 'combined'
            focal_alpha: Focal Loss的alpha参数
            focal_beta: Focal Loss的beta参数
            mse_weight: MSE损失的权重（当loss_type='combined'时使用）
        """
        super().__init__()
        self.loss_type = loss_type
        self.mse_weight = mse_weight
        
        if loss_type in ['focal', 'combined']:
            self.focal_loss = FocalLoss(alpha=focal_alpha, beta=focal_beta)
        
        if loss_type in ['mse', 'combined']:
            self.mse_loss = nn.MSELoss()
    
    def forward(self, pred, gt, mask=None):
        """
        Args:
            pred: (B, 8, H, W) 预测热图，值域[-1, 1]
            gt: (B, 8, H, W) 真实热图，值域[-1, 1]
            mask: (B, H, W) 可选mask，用于masked loss
        Returns:
            loss: 标量损失值
        """
        if mask is not None:
            # 应用mask
            mask = mask.unsqueeze(1)  # (B, 1, H, W)
            pred_masked = pred * mask
            gt_masked = gt * mask
        else:
            pred_masked = pred
            gt_masked = gt
        
        if self.loss_type == 'mse':
            loss = self.mse_loss(pred_masked, gt_masked)
        elif self.loss_type == 'focal':
            loss = self.focal_loss(pred_masked, gt_masked)
        elif self.loss_type == 'combined':
            focal = self.focal_loss(pred_masked, gt_masked)
            mse = self.mse_loss(pred_masked, gt_masked)
            loss = focal + self.mse_weight * mse
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")
        
        return loss
