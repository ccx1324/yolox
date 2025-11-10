# -*- coding: utf-8 -*-
# 50 张图、500 轮训练示例配置（COCO | YOLOX-S）
# 运行: python tools/train.py --config configs/yolox_s_50img_500ep_exp.py --viz-after 10

from pathlib import Path
import torch
import random
import numpy as np

# 固定随机种子，保证可复现
seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

exp_name = "yolox_s_50img_500ep_exp"
num_classes = 80
input_size = (640, 640)

# 读取 COCO 根目录
from src.utils.config_loader import get_data_config
_cfg = get_data_config().get('DATASETS', {})
_coco_root = _cfg.get('COCO', {}).get('ROOT', None)
if _coco_root is None:
    raise ValueError("请在 configs/data_config.yaml 中设置 DATASETS.COCO.ROOT")

# 使用可被多进程序列化的 collate 函数（Windows 下必须是可导入的顶层函数）
from src.data.collate import padded_collate as _padded_collate

# 数据增强（与完整配置风格一致）
from src.data.data_augment import (
    ComposeTransforms,
    ResizeTransform,
    RandomFlipTransform,
    BoxFormatTransform,
    ToTensorTransform,
    NormalizeTransform,
)

_transforms = ComposeTransforms([
    ResizeTransform(target_size=input_size, letterbox=True),
    RandomFlipTransform(p=0.5),
    BoxFormatTransform(in_fmt='xyxy', out_fmt='cxcywh'),
    ToTensorTransform(),
    NormalizeTransform(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Trainer 设置：500 个 epoch 完整遍历 50 张图
trainer = {
    'epochs': 2000,
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'use_amp': True,  # 显式开启混合精度
    'print_freq': 50,
    'log_grad_norm': False,  # 关闭梯度范数打印以减少开销
    # 放宽裁剪阈值并仅在前期使用，避免长期被“顶着剪”导致收敛受限
    'clip_grad_norm': 10.0,
    'clip_grad_until_step': 1200,  # 仅在前 1200 global steps 启用裁剪（更早放开）
    'warmup_steps': 400,    # 加长 warmup：前 400 step 从 0.1*lr 线性过渡到 lr
    'warmup_factor': 0.1,
    # 不设置 max_steps_per_epoch，完整遍历数据
}

# 模型
model = {
    'class': 'src.models.yolo_head.YOLOBody',
    'params': {
        'num_classes': num_classes,
        'phi': 's',
    }
}

# 训练数据加载器：限制样本到 50 张
train_loader = {
    'dataset': {
        'class': 'src.data.dataloading.COCODataset',
        'params': {
            'data_dir': _coco_root,
            'name': 'train2017',
            'img_size': input_size,
            'transforms': _transforms,
        }
    },
    'batch_size': 12,  # 提升 batch，若显存不足可调回 8 或改为梯度累积
    'num_workers': 0,  # Windows 小数据/重增强时，0 往往更快（避免多进程开销）
    'shuffle': True,
    'collate_fn': _padded_collate,
    'max_samples': 50,  # 关键：只用前 50 张图
}

# 优化器
optimizer = {
    'class': 'torch.optim.AdamW',
    'params': {
        # 提升起始学习率，结合放宽的梯度裁剪以提升有效更新幅度
        'lr': 2e-4,
        'weight_decay': 1e-3,  # 维持较低正则强度
    }
}

# 学习率调度器（可选）
scheduler = {
    'class': 'torch.optim.lr_scheduler.CosineAnnealingLR',
    'params': {
        'T_max': trainer['epochs'],
        'eta_min': 1e-5,
    }
}

# 损失函数
loss_fn = {
    'class': 'src.evaluater.loss.YOLOXLoss',
    'params': {
        'num_classes': num_classes,
        'strides': [8, 16, 32],
        # 调整回归项与 L1 权重，回归权重减小；切换到开根 IoU 提升小框稳定性
        'iou_type': 'iou',
        'iou_power': 0.5,
        'reg_weight': 2.0,
        'l1_wh_weight': 0.0,
        # 分类：开启 Focal Loss 与轻量标签平滑
        'use_focal': True,
        'focal_gamma': 2.5,   # 如仍有高分错类，可进一步提到 3.0
        'focal_alpha': 0.25,
        'label_smoothing': 0.02,  # 轻量平滑，降低过度自信但不过度稀释
        # 仍保留门控参数，后续若需要再开启
        'l1_enable_after_steps': 800,
        'label_assigner': {
            'class': 'src.evaluater.label_assigner.SimOTAAssigner',
            'params': {
                'num_classes': num_classes,
                # SimOTA 的 IoU 代价更“松”，减小极端匹配导致的梯度峰值
                'iou_gamma': 0.3,
                'cost_iou_weight': 2.0,
                'center_radius': 3.0,
            }
        }
    }
}

callbacks = []

config = {
    'trainer': trainer,
    'model': model,
    'train_loader': train_loader,
    'optimizer': optimizer,
    'scheduler': scheduler,
    'loss_fn': loss_fn,
    'callbacks': callbacks,
}
