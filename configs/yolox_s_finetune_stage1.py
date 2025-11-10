# -*- coding: utf-8 -*-
# 微调阶段1（基于你数据集）：较低学习率、轻量增强

from pathlib import Path
import torch
import random
import numpy as np

seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

exp_name = "yolox_s_finetune_stage1"
num_classes = 80  # TODO: 修改为你的类别数
input_size = (640, 640)

# 将你的数据集路径配置到 configs/data_config.yaml 再读取，或直接在此改成你的路径
from src.utils.config_loader import get_data_config
_cfg = get_data_config().get('DATASETS', {})
# 示例：使用 COCO 作为占位，实际请改成你的数据集
_data_root = _cfg.get('COCO', {}).get('ROOT', None)
_name = 'train2017'  # TODO: 改成你的 split 名称或直接指定 img_dir/ann_path
if _data_root is None:
    raise ValueError("请在 configs/data_config.yaml 中配置你的数据集根目录")

trainer = {
    'epochs': 100,
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'use_amp': True,
    'print_freq': 50,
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
    RandomFlipTransform(p=0.5),
    BoxFormatTransform(in_fmt='xyxy', out_fmt='cxcywh'),
    ToTensorTransform(),
    NormalizeTransform(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

train_loader = {
    'dataset': {
        'class': 'src.data.dataloading.COCODataset',  # TODO: 换成你自己的 Dataset 类
        'params': {
            'data_dir': _data_root,
            'name': _name,
            'img_size': input_size,
            'transforms': _transforms,
        }
    },
    'batch_size': 12,
    'num_workers': 4,
    'shuffle': True,
    'collate_fn': _padded_collate,
}

optimizer = {
    'class': 'torch.optim.AdamW',
    'params': {
        'lr': 1e-4,   # 微调阶段：较低学习率
        'weight_decay': 1e-3,
    }
}

scheduler = {
    'class': 'torch.optim.lr_scheduler.CosineAnnealingLR',
    'params': {
        'T_max': trainer['epochs'],
        'eta_min': 1e-5,
    }
}

loss_fn = {
    'class': 'src.evaluater.loss.YOLOXLoss',
    'params': {
        'num_classes': num_classes,
        'strides': [8, 16, 32],
        'iou_type': 'iou',
        'iou_power': 0.5,  # 先走 sqrt IoU 提升稳定性
        'reg_weight': 2.0,
        'l1_wh_weight': 0.0,
        'label_assigner': {
            'class': 'src.evaluater.label_assigner.SimOTAAssigner',
            'params': {
                'num_classes': num_classes,
                'iou_gamma': 0.3,
                'cost_iou_weight': 2.0,
                'center_radius': 3.0,
            }
        },
        'use_focal': True,
        'focal_alpha': 0.25,
        'focal_gamma': 2.0,
        'label_smoothing': 0.05,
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
