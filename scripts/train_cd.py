#!/usr/bin/env python3
"""
角点检测器训练脚本
"""
import sys
import os

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import argparse
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger

from cornerdetector.train import CornerDetectorLightning
from cornerdetector.data.datamodule import CornerDataModule


def parse_args():
    parser = argparse.ArgumentParser(description='训练角点检测器')
    
    # 数据参数
    parser.add_argument('--data_root', type=str, default='datasets',
                       help='数据集根目录')
    parser.add_argument('--scene_name', type=str, default='demo',
                       help='场景名称')
    parser.add_argument('--img_size', type=int, default=224,
                       help='图像大小')
    parser.add_argument('--heatmap_sigma', type=float, default=3.0,
                       help='高斯热图标准差')
    parser.add_argument('--use_mask', action='store_true',
                       help='是否使用mask')
    
    # 模型参数
    parser.add_argument('--encoder_type', type=str, default='dinov2_vitl14_reg',
                       choices=['dinov2_vits14_reg', 'dinov2_vitb14_reg', 
                               'dinov2_vitl14_reg', 'dinov2_vitg14_reg'],
                       help='DinoV2编码器类型')
    parser.add_argument('--encoder_freeze', action='store_true', default=True,
                       help='是否冻结编码器')
    parser.add_argument('--encoder_ckpt_path', type=str, default=None,
                       help='编码器checkpoint路径')
    parser.add_argument('--d_model', type=int, default=1024,
                       help='解码器特征维度')
    parser.add_argument('--nhead', type=int, default=16,
                       help='注意力头数')
    parser.add_argument('--num_decoder_layers', type=int, default=6,
                       help='解码器层数')
    parser.add_argument('--patch_size', type=int, default=14,
                       help='patch大小')
    parser.add_argument('--enable_flash_attn', action='store_true',
                       help='是否使用flash attention')
    parser.add_argument('--qk_norm', action='store_true', default=True,
                       help='是否对QK进行归一化')
    
    # 训练参数
    parser.add_argument('--batch_size', type=int, default=4,
                       help='批次大小')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='数据加载线程数')
    parser.add_argument('--max_epochs', type=int, default=100000,
                       help='最大训练轮数')
    parser.add_argument('--lr', type=float, default=1e-4,
                       help='学习率')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                       help='权重衰减')
    
    # 损失函数参数
    parser.add_argument('--loss_type', type=str, default='combined',
                       choices=['mse', 'focal', 'combined'],
                       help='损失函数类型')
    parser.add_argument('--focal_alpha', type=float, default=2.0,
                       help='Focal Loss alpha参数')
    parser.add_argument('--focal_beta', type=float, default=4.0,
                       help='Focal Loss beta参数')
    parser.add_argument('--mse_weight', type=float, default=0.2,
                       help='MSE损失权重（当loss_type=combined时使用）')
    
    # 其他参数
    parser.add_argument('--train_split', type=float, default=0.8,
                       help='训练集比例')
    parser.add_argument('--resume_from_checkpoint', type=str, default=None,
                       help='从checkpoint恢复训练')
    parser.add_argument('--output_dir', type=str, default='outputs',
                       help='输出目录')
    parser.add_argument('--project_name', type=str, default='corner_detector',
                       help='项目名称（用于日志）')
    parser.add_argument('--gpus', type=int, default=1,
                       help='GPU数量（已弃用，使用--devices）')
    parser.add_argument('--devices', type=int, default=1,
                       help='设备数量')
    parser.add_argument('--accelerator', type=str, default='auto',
                       choices=['auto', 'gpu', 'cpu'],
                       help='加速器类型')
    parser.add_argument('--precision', type=int, default=32,
                       choices=[16, 32],
                       help='训练精度')
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    # 创建数据模块
    datamodule = CornerDataModule(
        data_root=args.data_root,
        scene_name=args.scene_name,
        img_size=args.img_size,
        heatmap_sigma=args.heatmap_sigma,
        use_mask=args.use_mask,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        train_split=args.train_split,
    )
    
    # 创建模型
    model = CornerDetectorLightning(
        encoder_type=args.encoder_type,
        encoder_freeze=args.encoder_freeze,
        encoder_ckpt_path=args.encoder_ckpt_path,
        d_model=args.d_model,
        nhead=args.nhead,
        num_decoder_layers=args.num_decoder_layers,
        patch_size=args.patch_size,
        img_size=args.img_size,
        enable_flash_attn=args.enable_flash_attn,
        qk_norm=args.qk_norm,
        loss_type=args.loss_type,
        focal_alpha=args.focal_alpha,
        focal_beta=args.focal_beta,
        mse_weight=args.mse_weight,
        lr=args.lr,
        weight_decay=args.weight_decay,
        use_mask=args.use_mask,
        vis_interval=2000,  # 每20个epoch可视化一次
        output_dir=args.output_dir,
    )
    
    # 创建回调函数（基于训练损失保存）
    checkpoint_callback = ModelCheckpoint(
        dirpath=f'{args.output_dir}/checkpoints',
        filename='{epoch:02d}-{train_loss_epoch:.4f}',
        monitor='train_loss_epoch',
        mode='min',
        save_top_k=3,  # 保存最好的3个
        save_last=True,  # 保存最后一个
        every_n_epochs=2000,  # 每20个epoch保存一次
    )
    
    lr_monitor = LearningRateMonitor(logging_interval='step')
    
    # 创建日志记录器
    logger = TensorBoardLogger(
        save_dir=args.output_dir,
        name=args.project_name,
    )
    
    # 创建训练器（移除验证）
    # PyTorch Lightning 2.0+ 使用 devices 和 accelerator
    trainer_kwargs = {
        'max_epochs': args.max_epochs,
        'precision': args.precision,
        'callbacks': [checkpoint_callback, lr_monitor],
        'logger': logger,
        'log_every_n_steps': 1,  # 改为1，因为只有1个batch
        'enable_checkpointing': True,
    }
    
    # 设置设备和加速器（PyTorch Lightning 2.0+）
    if args.devices > 0:
        trainer_kwargs['devices'] = args.devices
        trainer_kwargs['accelerator'] = args.accelerator if args.accelerator != 'auto' else 'gpu'
    else:
        trainer_kwargs['devices'] = 'auto'
        trainer_kwargs['accelerator'] = 'auto'
    
    if args.resume_from_checkpoint:
        trainer_kwargs['ckpt_path'] = args.resume_from_checkpoint
    
    trainer = pl.Trainer(**trainer_kwargs)
    
    # 开始训练
    trainer.fit(model, datamodule)


if __name__ == '__main__':
    main()
