# -*- coding: utf-8 -*-
# YOLOX-S COCO 预训练（阶段2：收尾 15 epoch）
# 关闭重增强（此处即维持轻增强），可选打开 bbox L1 以细化宽高。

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

exp_name = "yolox_s_coco_pretrain_stage2"
num_classes = 80
input_size = (640, 640)

from src.utils.config_loader import get_data_config
_cfg = get_data_config().get('DATASETS', {})
_coco_root = _cfg.get('COCO', {}).get('ROOT', None)
if _coco_root is None:
    raise ValueError("请在 configs/data_config.yaml 中设置 DATASETS.COCO.ROOT")

trainer = {
    'epochs': 15,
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
        'class': 'src.data.dataloading.COCODataset',
        'params': {
            'data_dir': _coco_root,
            'name': 'train2017',
            'img_size': input_size,
            'transforms': _transforms,
        }
    },
    'batch_size': 16,
    'num_workers': 0,  # Windows 上训练更稳（避免多进程开销与潜在阻塞）
    'shuffle': True,
    'collate_fn': _padded_collate,
}

optimizer = {
    'class': 'torch.optim.AdamW',
    'params': {
        'lr': 1e-4,  # 收尾阶段降 lr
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
    'iou_type': 'ciou',    # 档B+：用 CIoU 提升覆盖与形状约束
    'iou_power': 1.0,      # 使用 (G/DI/CI)OU 时保持 1.0，不做开根
    'reg_weight': 3.2,     # 略增回归项权重，进一步提升贴合度，间接促进 obj 正样本质量
    'l1_wh_weight': 0.4,   # 轻增 wh L1，帮助宽高对齐
        'l1_enable_after_steps': 0,
        # 重点：进一步降低 obj 的负样本权重，缓解负样本规模效应，使 obj loss 下降更明显
        'neg_obj_weight': 0.10,
        'label_assigner': {
            'class': 'src.evaluater.label_assigner.SimOTAAssigner',
            'params': {
                'num_classes': num_classes,
                'iou_gamma': 0.5,
                # 提高 IoU 代价权重，并适度降低类别代价权重，让匹配更偏向高 IoU 候选
                'cost_iou_weight': 3.2,
                'cost_class_weight': 0.8,
                'center_radius': 2.3,  # 略放宽，兼顾大框覆盖
            }
        },
        'use_focal': True,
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
