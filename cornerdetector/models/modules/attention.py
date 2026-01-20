"""
Self-Attention Block for Corner Detection
参考 BoxDreamer 的 SelfAttentionBlock 实现
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.vision_transformer import Mlp
from timm.layers import DropPath


class LlamaRMSNorm(nn.Module):
    """RMS Normalization"""
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return (self.weight * hidden_states).to(input_dtype)


class Attention(nn.Module):
    """Multi-head Self-Attention"""
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        qk_norm: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        norm_layer: nn.Module = LlamaRMSNorm,
        enable_flash_attn: bool = False,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0, "dim should be divisible by num_heads"
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.enable_flash_attn = enable_flash_attn

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        enable_flash_attn = self.enable_flash_attn and (N > B)
        
        qkv = self.qkv(x)
        qkv_shape = (B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.view(qkv_shape).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)

        if enable_flash_attn:
            try:
                from flash_attn import flash_attn_func
                q = q.permute(0, 2, 1, 3)
                k = k.permute(0, 2, 1, 3)
                v = v.permute(0, 2, 1, 3)
                x = flash_attn_func(
                    q, k, v,
                    dropout_p=self.attn_drop.p if self.training else 0.0,
                    softmax_scale=self.scale,
                )
            except ImportError:
                enable_flash_attn = False
        
        if not enable_flash_attn:
            x = F.scaled_dot_product_attention(
                q, k, v,
                dropout_p=self.attn_drop.p if self.training else 0.0,
                scale=self.scale,
            )
            x = x.transpose(1, 2)
        
        x = x.reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class SelfAttentionBlock(nn.Module):
    """Self-Attention Block with Pre-norm, Multi-head Attention, MLP and Residual"""
    def __init__(
        self,
        hidden_size,
        num_heads,
        mlp_ratio=4.0,
        drop_path=0.0,
        enable_flash_attn=False,
        qk_norm=False,
        bias=True,
        rmsnorm=False,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.enable_flash_attn = enable_flash_attn

        # Pre-norm
        if rmsnorm:
            self.norm1 = LlamaRMSNorm(hidden_size=hidden_size, eps=1e-6)
        else:
            self.norm1 = nn.LayerNorm(hidden_size, eps=1e-6, bias=bias)
        
        # Multi-head attention
        self.attn = Attention(
            hidden_size,
            num_heads=num_heads,
            qkv_bias=bias,
            enable_flash_attn=enable_flash_attn,
            qk_norm=qk_norm,
        )

        # MLP branch
        if rmsnorm:
            self.norm2 = LlamaRMSNorm(hidden_size=hidden_size, eps=1e-6)
        else:
            self.norm2 = nn.LayerNorm(hidden_size, eps=1e-6, bias=bias)
        
        self.mlp = Mlp(
            in_features=hidden_size,
            hidden_features=int(hidden_size * mlp_ratio),
            act_layer=nn.GELU,
            drop=0,
            bias=bias
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x):
        """
        Args:
            x: (B, N, C) input features
        Returns:
            x: (B, N, C) output features
        """
        # Pre-norm attention with residual
        x_a = self.norm1(x)
        x_a = self.attn(x_a)
        x = x + self.drop_path(x_a)

        # Pre-norm MLP with residual
        x_m = self.norm2(x)
        x_m = self.mlp(x_m)
        x = x + self.drop_path(x_m)

        return x
