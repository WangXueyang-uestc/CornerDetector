# 角点检测器训练指南（CornerDetector）

## 快速开始

### 1. 环境与依赖（给别人用）

推荐用 **conda 创建一个新环境**（环境名随意，比如 `cornerdetector`），然后安装依赖：

```bash
conda create -n cornerdetector python=3.10 -y
conda activate cornerdetector

# 安装 PyTorch（示例：CUDA 11.8；如果对方是 CPU 或别的 CUDA 版本，请按官方指引替换）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# 其余依赖
pip install pytorch-lightning einops timm pillow numpy matplotlib
```

### 1.1 已验证版本（仅供参考，不要求环境名一致）

我们跑通的一套版本（供对齐排错用）：
- **Python**: 3.10.19
- **PyTorch**: 2.5.1+cu118（CUDA 11.8）
- **torchvision**: 0.20.1+cu118
- **PyTorch Lightning**: 2.6.0
- **einops**: 0.8.1
- **timm**: 1.0.22
- **matplotlib**: 3.9.4

### 2. 准备数据

数据格式：
```
datasets/
  demo/
    cat.jpg              # RGB图像
    cat_mask.png         # mask（可选）
    cat_bb8_3d.txt       # 8个角点的3D坐标（8行，每行3个值）
    cat_pose.npy         # 相机pose（4x4矩阵或3x4矩阵）
```

### 3. 运行训练

```bash
cd /home/xueyangwang/wxy/CornerDetector
python scripts/train_cd.py \
    --data_root datasets \
    --scene_name demo \
    --img_size 224 \
    --batch_size 1 \
    --max_epochs 100000 \
    --lr 1e-4 \
    --encoder_type dinov2_vitl14_reg \
    --d_model 1024 \
    --nhead 16 \
    --num_decoder_layers 6 \
    --loss_type combined \
    --mse_weight 0.2 \
    --devices 1
```

## 主要参数说明

### 数据参数
- `--data_root`: 数据集根目录（默认：datasets）
- `--scene_name`: 场景名称（默认：demo）
- `--img_size`: 图像大小（默认：224）
- `--heatmap_sigma`: 高斯热图标准差（默认：3.0）
- `--use_mask`: 是否使用mask进行加权损失
- `--num_workers`: 数据加载线程数（默认：4；demo 单图过拟合时设 0/1 也可以）

### 模型参数
- `--encoder_type`: DinoV2编码器类型
  - `dinov2_vits14_reg`: Small (384维)
  - `dinov2_vitb14_reg`: Base (768维)
  - `dinov2_vitl14_reg`: Large (1024维) **推荐**
  - `dinov2_vitg14_reg`: Giant (1536维)
- `--d_model`: 解码器特征维度（默认：1024）
- `--nhead`: 注意力头数（默认：16）
- `--num_decoder_layers`: 解码器层数（默认：6）
- `--patch_size`: patch大小（默认：14，DinoV2固定值）

### 训练参数
- `--batch_size`: 批次大小（默认：4；demo 单图过拟合一般用 1）
- `--max_epochs`: 最大训练轮数（默认：100000）
- `--lr`: 学习率（默认：1e-4）
- `--weight_decay`: 权重衰减（默认：1e-4）
- `--loss_type`: 损失函数类型（`mse`, `focal`, `combined`）
- `--mse_weight`: 当 `loss_type=combined` 时 MSE 的权重（当前脚本默认：0.2；建议 0.05~0.5 之间调）

### 其他参数
- `--output_dir`: 输出目录（默认：outputs）
- `--devices`: GPU数量（默认：1）
- `--precision`: 训练精度（16或32，默认：32）

## 常见问题

### 1. 内存不足
- 减小`batch_size`
- 使用`--precision 16`进行混合精度训练
- 使用较小的编码器（`dinov2_vits14_reg`或`dinov2_vitb14_reg`）

### 2. 数据集加载失败
- 检查数据文件是否存在
- 确认文件名格式正确
- 检查`cat_bb8_3d.txt`是否包含8行，每行3个值

### 3. DinoV2下载失败
- 确保网络连接正常
- 或使用`--encoder_ckpt_path`指定本地模型路径

## 输出文件

训练完成后，会在`outputs/`目录下生成：
- `checkpoints/`: 模型checkpoint文件
- `corner_detector/`: TensorBoard日志文件
- `visualizations/`: 每隔若干 epoch 输出对比图（GT vs Pred）

## 图像预处理说明
- **resize**：数据集里会把输入 RGB resize 到 `img_size × img_size`（默认 224×224）。
- **归一化**：先把像素除以 255 映射到 [0, 1]，再在编码器里做 ImageNet mean/std 标准化。

## 可视化（GT vs Pred 对比图）
训练默认**不跑 validation loop**，而是按 interval 保存对比图：
- 左图：GT 角点（来自数据集 `corners_2d`）画在原图上
- 右图：预测热图 argmax 得到的 8 个角点画在原图上
- 输出：`outputs/visualizations/epoch_XXXX.png`

## 可视化

使用TensorBoard查看训练过程：
```bash
tensorboard --logdir outputs/corner_detector
```
