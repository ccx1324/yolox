# -*- coding: utf-8 -*-
# 小数据过拟合测试配置：用极小样本快速验证网络与损失是否能收敛到训练集

import torch
import random
import numpy as np

seed = 123
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

exp_name = "yolox_s_overfit_tiny"
num_classes = 80  # 若你的数据集类别数不同，请改这里
input_size = (640, 640)

# 从 data_config.yaml 读取数据根目录，继续沿用 COCO 的读取方式；你也可以改成你自己的数据集
from src.utils.config_loader import get_data_config
_cfg = get_data_config().get('DATASETS', {})
_coco_root = _cfg.get('COCO', {}).get('ROOT', None)
if _coco_root is None:
    raise ValueError("请在 configs/data_config.yaml 中设置 DATASETS.COCO.ROOT，或改此配置文件到你的数据集路径")

trainer = {
    'epochs': 50,                 # 过拟合 50 轮足够观察
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'use_amp': False,             # 过拟合调试可先关 AMP，便于稳定和一致性
    'print_freq': 5,              # 更频繁的日志
    'log_grad_norm': False,
    'scheduler_step_on': 'epoch', # 保持默认
}

model = {
    'class': 'src.models.yolo_head.YOLOBody',
    'params': {
        'num_classes': num_classes,
        'phi': 's',
    }
}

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
    RandomFlipTransform(p=0.0),  # 关闭随机增强，便于过拟合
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
    'batch_size': 4,
    'num_workers': 0,          # Windows 下过拟合小样本建议设为 0，最稳
    'shuffle': True,
    'pin_memory': True,
    'drop_last': False,
    'max_samples': 8,          # 关键：只取极少量样本做过拟合
    'collate_fn': _padded_collate,
}

optimizer = {
    'class': 'torch.optim.AdamW',
    'params': {
        'lr': 5e-4,           # 稍高学习率，便于快速拟合；若震荡可降到 2e-4
        'weight_decay': 0.0,  # 过拟合测试关闭正则
    }
}

# 过拟合测试可直接不设 scheduler；如需可改为小 T_max 的 cosine
scheduler = None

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
                'iou_gamma': 0.3,
                'cost_iou_weight': 2.0,
                'center_radius': 3.0,
            }
        },
        'use_focal': False,        # 先关掉 focal/平滑，有助于更快拟合
        'label_smoothing': 0.0,
    }
}

config = {
    'trainer': trainer,
    'model': model,
    'train_loader': train_loader,
    'optimizer': optimizer,
    'scheduler': scheduler,
    'loss_fn': loss_fn,
}
