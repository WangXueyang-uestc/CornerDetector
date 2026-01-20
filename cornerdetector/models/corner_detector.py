"""
角点检测器完整模型
组合编码器和解码器
"""
import torch
import torch.nn as nn
from .encoder import DinoV2Encoder
from .decoder import CornerDecoder


class CornerDetector(nn.Module):
    """角点检测器模型"""
    
    def __init__(
        self,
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
        """
        super().__init__()
        
        # 编码器
        self.encoder = DinoV2Encoder(
            model_type=encoder_type,
            freeze=encoder_freeze,
            ckpt_path=encoder_ckpt_path,
        )
        
        # 获取编码器输出维度
        # DinoV2-ViT-L/14的输出维度是1024
        encoder_dim = {
            'dinov2_vits14_reg': 384,
            'dinov2_vitb14_reg': 768,
            'dinov2_vitl14_reg': 1024,
            'dinov2_vitg14_reg': 1536,
        }[encoder_type]
        
        # 如果编码器维度和解码器维度不同，需要投影层
        if encoder_dim != d_model:
            self.proj = nn.Linear(encoder_dim, d_model)
        else:
            self.proj = nn.Identity()
        
        # 解码器
        self.decoder = CornerDecoder(
            d_model=d_model,
            nhead=nhead,
            num_decoder_layers=num_decoder_layers,
            patch_size=patch_size,
            img_size=img_size,
            enable_flash_attn=enable_flash_attn,
            qk_norm=qk_norm,
        )
    
    def forward(self, x):
        """
        Args:
            x: (B, C, H, W) RGB图像，值域[0, 1]
        Returns:
            heatmaps: (B, 8, H, W) 8个角点的热图，值域[-1, 1]
        """
        # 编码
        features = self.encoder(x)  # (B, N, encoder_dim)
        
        # 投影到解码器维度
        features = self.proj(features)  # (B, N, d_model)
        
        # 解码
        heatmaps = self.decoder(features)  # (B, 8, H, W)
        
        return heatmaps
