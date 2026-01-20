"""
PyTorch Lightning训练模块
"""
import torch
import pytorch_lightning as pl
from torchmetrics.aggregation import MeanMetric
import numpy as np
import matplotlib.pyplot as plt
import os
from PIL import Image
import torch.nn.functional as F

from .models.corner_detector import CornerDetector
from .utils.losses import HeatmapLoss


class CornerDetectorLightning(pl.LightningModule):
    """角点检测器Lightning模块"""
    
    def __init__(
        self,
        # 模型参数
        encoder_type='dinov2_vitl14_reg',
        encoder_freeze=True,
        encoder_ckpt_path=None,
        d_model=1024,
        nhead=16,
        num_decoder_layers=6,
        patch_size=14,
        img_size=224,
        enable_flash_attn=False,
        qk_norm=True,
        # 损失函数参数
        loss_type='focal',
        focal_alpha=2.0,
        focal_beta=4.0,
        mse_weight=0.0,
        # 优化器参数
        lr=1e-4,
        weight_decay=1e-4,
        # 其他参数
        use_mask=False,
        vis_interval=20,  # 可视化间隔
        output_dir=None,  # 输出目录
    ):
        """
        Args:
            encoder_type: DinoV2模型类型
            encoder_freeze: 是否冻结编码器
            encoder_ckpt_path: 编码器checkpoint路径
            d_model: 解码器特征维度
            nhead: 注意力头数
            num_decoder_layers: 解码器层数
            patch_size: patch大小
            img_size: 图像大小
            enable_flash_attn: 是否使用flash attention
            qk_norm: 是否对QK进行归一化
            loss_type: 损失函数类型 ('mse', 'focal', 'combined')
            focal_alpha: Focal Loss的alpha参数
            focal_beta: Focal Loss的beta参数
            mse_weight: MSE损失权重
            lr: 学习率
            weight_decay: 权重衰减
            use_mask: 是否使用mask
        """
        super().__init__()
        self.save_hyperparameters()
        
        # 初始化模型
        self.model = CornerDetector(
            encoder_type=encoder_type,
            encoder_freeze=encoder_freeze,
            encoder_ckpt_path=encoder_ckpt_path,
            d_model=d_model,
            nhead=nhead,
            num_decoder_layers=num_decoder_layers,
            patch_size=patch_size,
            img_size=img_size,
            enable_flash_attn=enable_flash_attn,
            qk_norm=qk_norm,
        )
        
        # 初始化损失函数
        self.criterion = HeatmapLoss(
            loss_type=loss_type,
            focal_alpha=focal_alpha,
            focal_beta=focal_beta,
            mse_weight=mse_weight,
        )
        
        # 训练指标
        self.train_loss = MeanMetric()
        
        self.use_mask = use_mask
        self.vis_interval = vis_interval
        self.output_dir = output_dir
    
    def forward(self, x):
        """前向传播"""
        return self.model(x)
    
    def training_step(self, batch, batch_idx):
        """训练步骤"""
        images = batch['image']  # (B, C, H, W)
        heatmaps_gt = batch['heatmaps']  # (B, 8, H, W)
        mask = batch.get('mask', None)  # (B, H, W) 可选
        
        # 前向传播
        heatmaps_pred = self.model(images)  # (B, 8, H, W)
        
        # 计算损失
        loss = self.criterion(heatmaps_pred, heatmaps_gt, mask)
        
        # 记录指标
        self.train_loss.update(loss.item())
        self.log('train_loss', loss, on_step=True, on_epoch=True, 
                prog_bar=True, logger=True)
        
        return loss
    
    def on_train_epoch_end(self):
        """训练epoch结束"""
        self.log('train_loss_epoch', self.train_loss.compute(), 
                on_epoch=True, logger=True)
        self.train_loss.reset()
        
        # 每20个epoch可视化一次
        current_epoch = self.current_epoch + 1
        if current_epoch % self.vis_interval == 0:
            self._visualize_predictions()
    
    def _visualize_predictions(self):
        """可视化预测结果：左边GT角点，右边预测角点"""
        if self.output_dir is None:
            return
        
        # 获取一个batch的数据
        dataloader = self.trainer.train_dataloader
        if dataloader is None:
            return
        
        try:
            batch = next(iter(dataloader))
        except:
            return
        
        # 确保数据在正确的设备上
        device = next(self.model.parameters()).device
        images = batch['image'].to(device)  # (B, C, H, W)
        heatmaps_gt = batch['heatmaps'].to(device)  # (B, 8, H, W)
        corners_2d_gt = batch.get('corners_2d', None)  # (B, 8, 2) GT角点坐标
        if corners_2d_gt is not None:
            corners_2d_gt = corners_2d_gt.to(device)
        
        # 预测
        self.model.eval()
        with torch.no_grad():
            heatmaps_pred = self.model(images)
        self.model.train()
        
        # 只可视化第一个样本，移到CPU
        img = images[0].cpu()  # (C, H, W)
        heatmap_pred = heatmaps_pred[0].cpu()  # (8, H, W)
        
        # 获取GT角点坐标（如果数据集提供了）
        if corners_2d_gt is not None:
            corners_gt = corners_2d_gt[0].cpu().numpy()  # (8, 2)
        else:
            # 如果没有，从热图中提取
            heatmap_gt = heatmaps_gt[0].cpu()  # (8, H, W)
            corners_gt = self._extract_corners_from_heatmap(heatmap_gt)  # (8, 2)
        
        # 从预测热图中提取角点位置
        corners_pred = self._extract_corners_from_heatmap(heatmap_pred)  # (8, 2)
        
        # 绘制对比图
        self._draw_comparison(img, corners_gt, corners_pred, self.current_epoch + 1)
    
    def _extract_corners_from_heatmap(self, heatmap):
        """
        从热图中提取角点位置（取最大值位置）
        Args:
            heatmap: (8, H, W) 热图，值域[-1, 1]
        Returns:
            corners: (8, 2) 角点坐标 [x, y]
        """
        # 将热图从[-1, 1]映射到[0, 1]
        heatmap = (heatmap + 1) / 2
        
        corners = []
        for i in range(8):
            h = heatmap[i]  # (H, W)
            # 找到最大值位置
            max_val, max_idx = h.max(), h.argmax()
            if max_val > 0.1:  # 阈值过滤
                y = max_idx // h.shape[1]
                x = max_idx % h.shape[1]
                corners.append([x, y])
            else:
                corners.append([0, 0])
        
        return np.array(corners)
    
    def _draw_comparison(self, img, corners_gt, corners_pred, epoch):
        """
        绘制对比图：左边GT，右边预测
        Args:
            img: (C, H, W) 原始图像，值域[0, 1]
            corners_gt: (8, 2) GT角点坐标
            corners_pred: (8, 2) 预测角点坐标
            epoch: 当前epoch
        """
        # 转换图像格式
        img_np = img.permute(1, 2, 0).numpy()  # (H, W, C)
        img_np = np.clip(img_np, 0, 1)
        
        # 创建对比图
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        
        # 左边：GT角点
        axes[0].imshow(img_np)
        axes[0].scatter(corners_gt[:, 0], corners_gt[:, 1], 
                       c='red', s=50, marker='o', 
                       edgecolors='yellow', linewidths=2, label='GT Corners')
        for i, (x, y) in enumerate(corners_gt):
            axes[0].text(x, y, str(i+1), color='yellow', 
                        fontsize=10, ha='center', va='center',
                        bbox=dict(boxstyle='round', facecolor='red', alpha=0.7))
        axes[0].set_title(f'Ground Truth (Epoch {epoch})')
        axes[0].axis('off')
        axes[0].legend()
        
        # 右边：预测角点
        axes[1].imshow(img_np)
        axes[1].scatter(corners_pred[:, 0], corners_pred[:, 1], 
                       c='blue', s=50, marker='o', 
                       edgecolors='cyan', linewidths=2, label='Predicted Corners')
        for i, (x, y) in enumerate(corners_pred):
            axes[1].text(x, y, str(i+1), color='cyan', 
                        fontsize=10, ha='center', va='center',
                        bbox=dict(boxstyle='round', facecolor='blue', alpha=0.7))
        axes[1].set_title(f'Predicted (Epoch {epoch})')
        axes[1].axis('off')
        axes[1].legend()
        
        plt.tight_layout()
        
        # 保存图片
        vis_dir = os.path.join(self.output_dir, 'visualizations')
        os.makedirs(vis_dir, exist_ok=True)
        save_path = os.path.join(vis_dir, f'epoch_{epoch:04d}.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"可视化已保存: {save_path}")
    
    def configure_optimizers(self):
        """配置优化器和学习率调度器"""
        # 只优化解码器参数（如果编码器被冻结）
        if self.hparams.encoder_freeze:
            params = list(self.model.decoder.parameters())
            if hasattr(self.model, 'proj') and not isinstance(self.model.proj, torch.nn.Identity):
                params += list(self.model.proj.parameters())
        else:
            params = self.model.parameters()
        
        optimizer = torch.optim.AdamW(
            params,
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay,
        )
        
        # 学习率调度器（可选）
        max_epochs = self.trainer.max_epochs if self.trainer else 100
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max_epochs,
            eta_min=1e-6,
        )
        
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'interval': 'epoch',
            }
        }
