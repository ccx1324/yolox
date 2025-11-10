# -*- coding: utf-8 -*-
# 小规模过拟合测试配置（COCO | YOLOX-S）
# 目标：在极小子集上迅速将训练损失降到很低，用于验证模型与损失/数据链路正确性。
# 运行: python tools/train.py --config configs/yolox_s_overfit_exp.py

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

overfit_name = "yolox_s_overfit_exp"
num_classes = 80
input_size = (640, 640)

# 读取 COCO 根目录
from src.utils.config_loader import get_data_config
_cfg = get_data_config().get('DATASETS', {})
_coco_root = _cfg.get('COCO', {}).get('ROOT', None)
if _coco_root is None:
    raise ValueError("请在 configs/data_config.yaml 中设置 DATASETS.COCO.ROOT")

# 调试安全的 padded collate（与完整配置一致）
import torch as _torch

def _padded_collate(batch):
    images, targets = zip(*batch)
    max_h = max(img.shape[1] for img in images)
    max_w = max(img.shape[2] for img in images)
    bsz = len(images)
    c = images[0].shape[0]
    device = images[0].device
    dtype = images[0].dtype
    padded_images = _torch.zeros((bsz, c, max_h, max_w), dtype=dtype, device=device)
    for i, img in enumerate(images):
        _, h, w = img.shape
        padded_images[i, :, :h, :w] = img

    max_num = 0
    for t in targets:
        boxes = t.get('boxes')
        if boxes is None:
            continue
        n = int(boxes.shape[0]) if hasattr(boxes, 'shape') else len(boxes)
        max_num = max(max_num, n)

    if max_num == 0:
        padded_targets = _torch.full((bsz, 1, 5), -1.0, dtype=_torch.float32, device=device)
    else:
        padded_targets = _torch.full((bsz, max_num, 5), -1.0, dtype=_torch.float32, device=device)
        for i, t in enumerate(targets):
            boxes = t.get('boxes')
            labels = t.get('labels')
            if boxes is None or (hasattr(boxes, 'shape') and boxes.shape[0] == 0):
                continue
            boxes_t = boxes if isinstance(boxes, _torch.Tensor) else _torch.tensor(boxes, dtype=_torch.float32)
            labels_t = labels if isinstance(labels, _torch.Tensor) else _torch.tensor(labels, dtype=_torch.float32)
            n = boxes_t.shape[0]
            padded_targets[i, :n, 0] = labels_t.float()
            padded_targets[i, :n, 1:5] = boxes_t.float()

    return padded_images, padded_targets

# 数据增强：关闭随机性（便于稳定过拟合）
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
    RandomFlipTransform(p=0.0),  # 关闭随机翻转
    BoxFormatTransform(in_fmt='xyxy', out_fmt='cxcywh'),
    ToTensorTransform(),
    NormalizeTransform(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Trainer 设置：多轮迭代，逐步拟合小子集
trainer = {
    'epochs': 10,  # 可按需要提高到 30/50 直到明显过拟合
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'use_amp': False,  # 过拟合调试更直观
    'print_freq': 1,   # 每步打印
    # 不限制每个 epoch 的步数，完整遍历小子集
}

# 模型
model = {
    'class': 'src.models.yolo_head.YOLOBody',
    'params': {
        'num_classes': num_classes,
        'phi': 's',
    }
}

# 极小子集（例如前 32 张），小批量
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
    'num_workers': 0,
    'shuffle': True,
    'collate_fn': _padded_collate,
    'max_samples': 32,  # 小规模过拟合关键开关
}

# Optimizer：增大学习率，去掉 weight_decay 以利于快速拟合
optimizer = {
    'class': 'torch.optim.AdamW',
    'params': {
        'lr': 1e-3,
        'weight_decay': 0.0,
    }
}

# 不使用 LR 调度器/损失权重调度器，保持稳定
# scheduler = {...}
# loss_weight_scheduler = {...}

loss_fn = {
    'class': 'src.evaluater.loss.YOLOXLoss',
    'params': {
        'num_classes': num_classes,
        'strides': [8, 16, 32],
        'label_assigner': {
            'class': 'src.evaluater.label_assigner.SimOTAAssigner',
            'params': {
                'num_classes': num_classes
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
    'loss_fn': loss_fn,
    'callbacks': callbacks,
}
