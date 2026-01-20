"""
DinoV2 Encoder for Corner Detection
参考 BoxDreamer 的 DinoV2Wrapper 实现
"""
import torch
import torch.nn as nn
from torchvision import models

_RESNET_MEAN = [0.485, 0.456, 0.406]
_RESNET_STD = [0.229, 0.224, 0.225]


class DinoV2Encoder(nn.Module):
    """DinoV2编码器，用于提取图像patch特征"""
    
    def __init__(self, model_type='dinov2_vitl14_reg', freeze=True, ckpt_path=None):
        """
        Args:
            model_type: DinoV2模型类型，可选 'dinov2_vits14_reg', 'dinov2_vitb14_reg', 
                       'dinov2_vitl14_reg', 'dinov2_vitg14_reg'
            freeze: 是否冻结编码器参数
            ckpt_path: 本地checkpoint路径，如果为None则从torch.hub加载
        """
        super().__init__()
        self.model_type = model_type
        assert self.model_type in ['dinov2_vits14_reg', 'dinov2_vitb14_reg', 
                                   'dinov2_vitl14_reg', 'dinov2_vitg14_reg']
        self.freeze = freeze
        self.ckpt_path = ckpt_path
        self.model = None
        
        self._load_model()
    
    def _load_model(self):
        """加载DinoV2模型"""
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f'Loading DinoV2 model: {self.model_type} on {device}...')
        try:
            if self.ckpt_path is not None:
                print(f'Loading model from {self.ckpt_path}')
                self.model = torch.hub.load(self.ckpt_path, self.model_type, 
                                           trust_repo=True, source='local')
            else:
                print('Loading model from torch.hub (this may take a while on first run)...')
                self.model = torch.hub.load('facebookresearch/dinov2', self.model_type, 
                                          trust_repo=True)
            print('Model loaded successfully!')
        except Exception as e:
            print(f'Error loading model: {e}')
            raise
        
        self.model = self.model.to(device)
        
        if self.freeze:
            self.model.eval()
            for param in self.model.parameters():
                param.requires_grad = False
    
    def _resnet_normalize_image(self, img: torch.Tensor) -> torch.Tensor:
        """ImageNet标准化"""
        mean = torch.tensor(_RESNET_MEAN, device=img.device, 
                          requires_grad=False).view(1, 3, 1, 1)
        std = torch.tensor(_RESNET_STD, device=img.device, 
                         requires_grad=False).view(1, 3, 1, 1)
        return (img - mean) / std
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W) RGB图像，值域[0, 1]
        Returns:
            features: (B, N, D) patch特征，N为patch数量，D为特征维度
        """
        # 标准化
        x = self._resnet_normalize_image(x)
        
        # 提取特征
        if self.freeze:
            with torch.no_grad():
                features = self.model.forward_features(x)['x_norm_patchtokens']
        else:
            features = self.model.forward_features(x)['x_norm_patchtokens']
        
        return features
