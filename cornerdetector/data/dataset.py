"""
角点检测数据集
读取RGB图像、mask（可选）、8个角点的2D坐标，生成高斯热图
"""
import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image


def generate_gaussian_heatmap(shape, center, sigma=3.0):
    """
    生成2D高斯热图
    Args:
        shape: (H, W) 热图形状
        center: (x, y) 中心点坐标
        sigma: 高斯核标准差
    Returns:
        heatmap: (H, W) 高斯热图，值域[0, 1]
    """
    H, W = shape
    x, y = center
    
    # 创建坐标网格
    y_coords, x_coords = np.ogrid[:H, :W]
    
    # 计算高斯分布
    heatmap = np.exp(-((x_coords - x) ** 2 + (y_coords - y) ** 2) / (2 * sigma ** 2))
    
    return heatmap.astype(np.float32)


def project_3d_to_2d(points_3d, K, R, t):
    """
    将3D点投影到2D
    Args:
        points_3d: (N, 3) 3D点坐标
        K: (3, 3) 相机内参矩阵
        R: (3, 3) 旋转矩阵
        t: (3,) 平移向量
    Returns:
        points_2d: (N, 2) 2D点坐标
    """
    # 转换为齐次坐标
    points_3d_homo = np.concatenate([points_3d, np.ones((points_3d.shape[0], 1))], axis=1)
    
    # 世界坐标到相机坐标
    RT = np.hstack([R, t.reshape(3, 1)])
    points_cam = (RT @ points_3d_homo.T).T
    
    # 投影到图像平面
    points_2d_homo = (K @ points_cam.T).T
    points_2d = points_2d_homo[:, :2] / (points_2d_homo[:, 2:3] + 1e-8)
    
    return points_2d


class CornerDataset(Dataset):
    """角点检测数据集"""
    
    def __init__(
        self,
        data_root,
        scene_name='demo',
        img_size=224,
        heatmap_sigma=3.0,
        use_mask=False,
    ):
        """
        Args:
            data_root: 数据集根目录
            scene_name: 场景名称（如'demo'）
            img_size: 图像大小
            heatmap_sigma: 高斯热图标准差
            use_mask: 是否使用mask
        """
        self.data_root = data_root
        self.scene_name = scene_name
        self.scene_dir = os.path.join(data_root, scene_name)
        self.img_size = img_size
        self.heatmap_sigma = heatmap_sigma
        self.use_mask = use_mask
        
        # 查找所有图像文件
        self.image_files = []
        for ext in ['.jpg', '.png', '.jpeg']:
            files = [f for f in os.listdir(self.scene_dir) 
                    if f.endswith(ext) and not f.endswith('_mask.png') and not f.endswith('mask.png')]
            if files:
                self.image_files = files
                break
        
        if len(self.image_files) == 0:
            raise ValueError(f"No image files found in {self.scene_dir}")
        
        # 加载3D角点坐标（所有图像共享）
        # 尝试多种可能的文件名格式
        bb8_candidates = [
            f'{scene_name}_bb8_3d.txt',
            'bb8_3d.txt',
            '*_bb8_3d.txt',
            '*bb8*.txt',
        ]
        bb8_3d_path = None
        for candidate in bb8_candidates:
            if '*' in candidate:
                # 通配符匹配
                matches = glob.glob(os.path.join(self.scene_dir, candidate))
                if matches:
                    bb8_3d_path = matches[0]
                    break
            else:
                candidate_path = os.path.join(self.scene_dir, candidate)
                if os.path.exists(candidate_path):
                    bb8_3d_path = candidate_path
                    break
        
        # 如果还没找到，遍历所有文件
        if bb8_3d_path is None:
            for f in os.listdir(self.scene_dir):
                if 'bb8' in f.lower() and f.endswith('.txt'):
                    bb8_3d_path = os.path.join(self.scene_dir, f)
                    break
        
        if bb8_3d_path and os.path.exists(bb8_3d_path):
            self.corners_3d = np.loadtxt(bb8_3d_path)  # (8, 3)
            if len(self.corners_3d.shape) == 1:
                # 如果只有一行，reshape
                self.corners_3d = self.corners_3d.reshape(-1, 3)
            assert self.corners_3d.shape[0] == 8, f"Expected 8 corners, got {self.corners_3d.shape[0]}"
        else:
            raise ValueError(f"BB8 3D file not found in {self.scene_dir}")
        
        # 加载相机内参（如果有）
        self.K = None
        K_path = os.path.join(self.scene_dir, 'K.npy')
        if os.path.exists(K_path):
            self.K = np.load(K_path)
        else:
            # 使用默认内参（假设焦距为图像宽度）
            self.K = np.array([
                [self.img_size, 0, self.img_size / 2],
                [0, self.img_size, self.img_size / 2],
                [0, 0, 1]
            ], dtype=np.float32)
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        # 加载图像
        img_name = self.image_files[idx]
        img_path = os.path.join(self.scene_dir, img_name)
        img = Image.open(img_path).convert('RGB')
        img = img.resize((self.img_size, self.img_size))
        img = np.array(img).astype(np.float32) / 255.0
        img = torch.from_numpy(img).permute(2, 0, 1)  # (C, H, W)
        
        # 加载mask（可选）
        mask = None
        if self.use_mask:
            # 尝试多种mask文件名格式
            base_name = os.path.splitext(img_name)[0]
            mask_candidates = [
                f'{base_name}_mask.png',
                f'{base_name}mask.png',
                f'{self.scene_name}_mask.png',
            ]
            mask_path = None
            for candidate in mask_candidates:
                candidate_path = os.path.join(self.scene_dir, candidate)
                if os.path.exists(candidate_path):
                    mask_path = candidate_path
                    break
            
            if mask_path and os.path.exists(mask_path):
                mask = Image.open(mask_path).convert('L')
                mask = mask.resize((self.img_size, self.img_size))
                mask = np.array(mask).astype(np.float32) / 255.0
                mask = torch.from_numpy(mask)  # (H, W)
            else:
                # 如果没有mask，创建一个全1的mask
                mask = torch.ones(self.img_size, self.img_size)
        
        # 加载pose
        base_name = os.path.splitext(img_name)[0]
        pose_candidates = [
            os.path.join(self.scene_dir, f'{base_name}_pose.npy'),
            os.path.join(self.scene_dir, f'{self.scene_name}_pose.npy'),
            os.path.join(self.scene_dir, 'pose.npy'),
        ]
        pose_path = None
        for candidate in pose_candidates:
            if os.path.exists(candidate):
                pose_path = candidate
                break
        
        if pose_path and os.path.exists(pose_path):
            pose = np.load(pose_path, allow_pickle=True)
            if pose.shape == (4, 4):
                R = pose[:3, :3]
                t = pose[:3, 3]
            elif len(pose.shape) == 2 and pose.shape[0] == 3:
                R = pose[:3, :3] if pose.shape[1] >= 3 else np.eye(3)
                t = pose[:3, 3] if pose.shape[1] >= 4 else np.zeros(3)
            else:
                # 使用默认pose（单位矩阵）
                R = np.eye(3)
                t = np.zeros(3)
        else:
            # 使用默认pose（单位矩阵）
            R = np.eye(3)
            t = np.zeros(3)
        
        # 投影3D角点到2D
        corners_2d = project_3d_to_2d(self.corners_3d, self.K, R, t)  # (8, 2)
        
        # 将坐标缩放到图像尺寸
        # 注意：这里假设投影后的坐标已经在正确的图像坐标系中
        # 如果原始图像尺寸与img_size不同，需要根据实际图像尺寸进行缩放
        # 这里简化处理，直接clip到图像范围内
        corners_2d = np.clip(corners_2d, 0, self.img_size - 1)
        
        # 生成8个角点的高斯热图
        heatmaps = []
        for i in range(8):
            heatmap = generate_gaussian_heatmap(
                (self.img_size, self.img_size),
                corners_2d[i],
                sigma=self.heatmap_sigma
            )
            heatmaps.append(heatmap)
        
        heatmaps = np.stack(heatmaps, axis=0)  # (8, H, W)
        heatmaps = torch.from_numpy(heatmaps).float()
        
        # 将热图值域从[0, 1]映射到[-1, 1]（与模型输出保持一致）
        heatmaps = 2 * heatmaps - 1
        
        result = {
            'image': img,
            'heatmaps': heatmaps,
            'corners_2d': torch.from_numpy(corners_2d).float(),
        }
        
        if mask is not None:
            result['mask'] = mask
        
        return result
