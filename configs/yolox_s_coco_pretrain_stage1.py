# -*- coding: utf-8 -*-
# YOLOX-S COCO 预训练（阶段1）
# 说明：
# - 300 epoch 预训练建议拆分为两段：本阶段先跑 285 epoch；
# - 阶段2再跑 15 epoch（关闭重增强/可选打开 L1），见 yolox_s_coco_pretrain_stage2.py。

from pathlib import Path
import torch
import random
import numpy as np

# 固定随机种子
seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

exp_name = "yolox_s_coco_pretrain_stage1"
num_classes = 80
input_size = (640, 640)

# 读取 COCO 根目录
from src.utils.config_loader import get_data_config
_cfg = get_data_config().get('DATASETS', {})
_coco_root = _cfg.get('COCO', {}).get('ROOT', None)
if _coco_root is None:
    raise ValueError("请在 configs/data_config.yaml 中设置 DATASETS.COCO.ROOT")

# 训练器设置
trainer = {
    'epochs': 285,  # 阶段1：先跑 285 epoch
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'use_amp': True,
    'print_freq': 50,
    'log_grad_norm': False,
    'clip_grad_norm': 10.0,
    'clip_grad_until_step': 2000,
    'warmup_steps': 5 * 1000,  # 约等于 5 个 epoch（按每 epoch ~1000 step 粗略估）
    'warmup_factor': 0.1,
}

# 模型
model = {
    'class': 'src.models.yolo_head.YOLOBody',
    'params': {
        'num_classes': num_classes,
        'phi': 's',
    }
}

# 数据（COCO train2017 全量）
# 简化：不显式启用 Mosaic/MixUp（工程内有实现但流水线耦合较多）；
# 使用现有的 Resize+Flip+Normalize 组合做稳定预训练。
from src.data.data_augment import (
    ComposeTransforms,
    ResizeTransform,
    RandomFlipTransform,
    BoxFormatTransform,
    ToTensorTransform,
    NormalizeTransform,
)
from src.data.collate import padded_collate as _padded_collate

_transforms = ComposeTransforms([
    ResizeTransform(target_size=input_size, letterbox=True),
    RandomFlipTransform(p=0.5),
    BoxFormatTransform(in_fmt='xyxy', out_fmt='cxcywh'),
    ToTensorTransform(),
    NormalizeTransform(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# 验证集变换：去掉随机增强
_val_transforms = ComposeTransforms([
    ResizeTransform(target_size=input_size, letterbox=True),
    BoxFormatTransform(in_fmt='xyxy', out_fmt='cxcywh'),
    ToTensorTransform(),
    NormalizeTransform(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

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
    'batch_size': 32,   # 视显存而定；不足则调小
    'num_workers': 4,
    'shuffle': True,
    'collate_fn': _padded_collate,  # 使用 padded collate 以支持变长 GT
}

# 验证数据（COCO val2017），用于周期性 mAP 评估
val_loader = {
    'dataset': {
        'class': 'src.data.dataloading.COCODataset',
        'params': {
            'data_dir': _coco_root,
            'name': 'val2017',
            'img_size': input_size,
            'transforms': _val_transforms,
        }
    },
    'batch_size': 8,
    'num_workers': 0,  # Windows 上小数据评估用 0 更稳
    'shuffle': False,
    'collate_fn': _padded_collate,
}

# 优化器
optimizer = {
    'class': 'torch.optim.AdamW',
    'params': {
        'lr': 2e-4,
        'weight_decay': 1e-3,
    }
}

# 学习率调度
scheduler = {
    'class': 'torch.optim.lr_scheduler.CosineAnnealingLR',
    'params': {
        'T_max': trainer['epochs'],
        'eta_min': 1e-5,
    }
}

# 损失
loss_fn = {
    'class': 'src.evaluater.loss.YOLOXLoss',
    'params': {
        'num_classes': num_classes,
        'strides': [8, 16, 32],
        'iou_type': 'iou',
        'iou_power': 1.0,
        'reg_weight': 2.0,
        'l1_wh_weight': 0.0,
        'l1_enable_after_steps': 0,
        'label_assigner': {
            'class': 'src.evaluater.label_assigner.SimOTAAssigner',
            'params': {
                'num_classes': num_classes,
                'iou_gamma': 0.5,
                'cost_iou_weight': 2.0,
                'center_radius': 2.5,
            }
        },
        'use_focal': False,
        'label_smoothing': 0.0,
    }
}

callbacks = []

config = {
    'trainer': trainer,
    'model': model,
    'train_loader': train_loader,
    'val_loader': val_loader,
    'optimizer': optimizer,
    'scheduler': scheduler,
    'loss_fn': loss_fn,
    'callbacks': callbacks,
}
