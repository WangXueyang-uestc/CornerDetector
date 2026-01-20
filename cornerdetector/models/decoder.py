"""
Transformer Decoder for Corner Detection
参考 BoxDreamer 的 BETR 实现，输出8个角点的热图
"""
import torch
import torch.nn as nn
import numpy as np
from einops import rearrange
from .modules.attention import SelfAttentionBlock


def get_2d_sincos_pos_embed(embed_dim, grid_size, device=None):
    """
    生成2D正弦余弦位置编码
    Args:
        embed_dim: 嵌入维度
        grid_size: 网格大小 (H, W) 或 int
        device: 设备
    Returns:
        pos_embed: (1, H, W, embed_dim) -> (1, embed_dim, H, W)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    if isinstance(grid_size, tuple):
        grid_size_h, grid_size_w = grid_size
    else:
        grid_size_h = grid_size_w = grid_size
    
    grid_h = np.arange(grid_size_h, dtype=np.float32)
    grid_w = np.arange(grid_size_w, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)
    grid = np.stack(grid, axis=0)
    grid = grid.reshape([2, 1, grid_size_h, grid_size_w])
    
    # 生成1D位置编码
    def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
        assert embed_dim % 2 == 0
        omega = np.arange(embed_dim // 2, dtype=np.float64)
        omega /= embed_dim / 2.0
        omega = 1.0 / (10000 ** omega)
        
        pos = pos.reshape(-1)
        out = np.einsum('m,d->md', pos, omega)
        
        emb_sin = np.sin(out)
        emb_cos = np.cos(out)
        emb = np.concatenate([emb_sin, emb_cos], axis=1)
        return emb
    
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])
    emb = np.concatenate([emb_h, emb_w], axis=1)
    
    pos_embed = torch.from_numpy(emb).float()
    if device is not None:
        pos_embed = pos_embed.to(device)
    pos_embed = pos_embed.reshape(1, grid_size_h, grid_size_w, embed_dim)
    pos_embed = pos_embed.permute(0, 3, 1, 2)  # (1, embed_dim, H, W)
    return pos_embed


class CornerDecoder(nn.Module):
    """角点检测解码器，使用Transformer自注意力"""
    
    def __init__(
        self,
        d_model=768,
        nhead=12,
        num_decoder_layers=6,
        patch_size=14,
        img_size=224,
        enable_flash_attn=False,
        qk_norm=True,
    ):
        """
        Args:
            d_model: 特征维度
            nhead: 注意力头数
            num_decoder_layers: 解码器层数
            patch_size: patch大小（DinoV2默认14）
            img_size: 输入图像大小
            enable_flash_attn: 是否使用flash attention
            qk_norm: 是否对QK进行归一化
        """
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.patch_size = patch_size
        self.img_size = img_size
        self.num_patches = (img_size // patch_size) ** 2
        
        # 输入特征适配层（将DinoV2特征投影到d_model）
        self.input_proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        
        # Transformer解码器层
        self.attn_layers = nn.Sequential(
            *[
                SelfAttentionBlock(
                    hidden_size=d_model,
                    num_heads=nhead,
                    mlp_ratio=4.0,
                    drop_path=0.0,
                    enable_flash_attn=enable_flash_attn,
                    qk_norm=qk_norm,
                )
                for _ in range(num_decoder_layers)
            ]
        )
        
        # 热图输出头：输出8个角点的热图
        self.heatmap_head = nn.Sequential(
            nn.LayerNorm(d_model, eps=1e-6),
            nn.Linear(d_model, patch_size ** 2 * 8),  # 每个patch输出8个通道
        )
    
    def unpatchify(self, x, c):
        """
        将patch序列还原为图像
        Args:
            x: (B, L, patch_size^2 * c) patch序列
            c: 通道数
        Returns:
            imgs: (B, c, H, W) 图像
        """
        p = self.patch_size
        h = w = int(x.shape[1] ** 0.5)
        assert h * w == x.shape[1]
        
        x = x.reshape(x.shape[0], h, w, p, p, c)
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(x.shape[0], c, h * p, h * p)
        return imgs
    
    def forward(self, features):
        """
        Args:
            features: (B, N, D) DinoV2编码的特征，N为patch数量，D为特征维度
        Returns:
            heatmaps: (B, 8, H, W) 8个角点的热图
        """
        B, N, D = features.shape
        
        # 特征投影和归一化
        x = self.input_proj(features)
        x = self.norm(x)
        
        # 添加位置编码
        patch_grid_size = int(N ** 0.5)
        pos_emb = get_2d_sincos_pos_embed(
            self.d_model, 
            grid_size=(patch_grid_size, patch_grid_size),
            device=x.device
        )  # (1, d_model, H, W)
        pos_emb = pos_emb.permute(0, 2, 3, 1)  # (1, H, W, d_model)
        pos_emb = pos_emb.reshape(1, patch_grid_size * patch_grid_size, self.d_model)
        x = x + pos_emb.to(x.dtype)  # (B, N, d_model)
        
        # Transformer自注意力
        x = self.attn_layers(x)  # (B, N, d_model)
        
        # 生成热图
        heatmaps = self.heatmap_head(x)  # (B, N, patch_size^2 * 8)
        heatmaps = self.unpatchify(heatmaps, c=8)  # (B, 8, H, W)
        
        # 应用sigmoid并映射到[-1, 1]范围（与BoxDreamer保持一致）
        heatmaps = torch.sigmoid(heatmaps)
        heatmaps = 2 * heatmaps - 1
        
        return heatmaps
