"""
PyTorch Lightning DataModule for Corner Detection
"""
import torch
import pytorch_lightning as pl
from torch.utils.data import DataLoader
from .dataset import CornerDataset


class CornerDataModule(pl.LightningDataModule):
    """角点检测数据模块"""
    
    def __init__(
        self,
        data_root,
        scene_name='demo',
        img_size=224,
        heatmap_sigma=3.0,
        use_mask=False,
        batch_size=4,
        num_workers=4,
        train_split=0.8,
    ):
        """
        Args:
            data_root: 数据集根目录
            scene_name: 场景名称
            img_size: 图像大小
            heatmap_sigma: 高斯热图标准差
            use_mask: 是否使用mask
            batch_size: 批次大小
            num_workers: 数据加载线程数
            train_split: 训练集比例
        """
        super().__init__()
        self.data_root = data_root
        self.scene_name = scene_name
        self.img_size = img_size
        self.heatmap_sigma = heatmap_sigma
        self.use_mask = use_mask
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.train_split = train_split
        
        self.train_dataset = None
        self.val_dataset = None
    
    def setup(self, stage=None):
        """设置数据集"""
        if stage == 'fit' or stage is None:
            # 创建完整数据集
            full_dataset = CornerDataset(
                self.data_root,
                scene_name=self.scene_name,
                img_size=self.img_size,
                heatmap_sigma=self.heatmap_sigma,
                use_mask=self.use_mask,
            )
            
            # 划分训练集和验证集
            dataset_size = len(full_dataset)
            train_size = int(self.train_split * dataset_size)
            val_size = dataset_size - train_size
            
            # 确保训练集至少有一个样本
            if train_size == 0 and dataset_size > 0:
                train_size = 1
                val_size = dataset_size - 1
            
            # 确保验证集至少有一个样本（如果数据集足够大）
            if val_size == 0 and dataset_size > 1:
                train_size = dataset_size - 1
                val_size = 1
            
            # 简单划分（可以改为随机划分）
            if train_size > 0:
                self.train_dataset = torch.utils.data.Subset(
                    full_dataset, range(train_size)
                )
            else:
                # 如果数据集为空，创建一个空数据集
                self.train_dataset = torch.utils.data.Subset(full_dataset, [])
            
            if val_size > 0:
                self.val_dataset = torch.utils.data.Subset(
                    full_dataset, range(train_size, train_size + val_size)
                )
            else:
                # 如果验证集为空，使用训练集的最后一个样本
                if dataset_size > 0:
                    self.val_dataset = torch.utils.data.Subset(
                        full_dataset, [train_size - 1]
                    )
                else:
                    self.val_dataset = torch.utils.data.Subset(full_dataset, [])
        
        if stage == 'test' or stage is None:
            # 测试集使用完整数据集
            self.val_dataset = CornerDataset(
                self.data_root,
                scene_name=self.scene_name,
                img_size=self.img_size,
                heatmap_sigma=self.heatmap_sigma,
                use_mask=self.use_mask,
            )
    
    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=0,  # 小数据集用0避免多进程开销
            pin_memory=False,  # 小数据集不需要pin_memory
            persistent_workers=False,
        )
    
    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0,  # 小数据集用0避免多进程开销
            pin_memory=False,  # 小数据集不需要pin_memory
            persistent_workers=False,
        )
    
    def test_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )
