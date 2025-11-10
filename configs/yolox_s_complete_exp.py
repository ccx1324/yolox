# -*- coding: utf-8 -*-
# 完整可运行训练配置（COCO | YOLOX-S）
# 运行: python tools/train.py --config configs/yolox_s_complete_exp.py

from pathlib import Path
import torch

# 基本参数
exp_name = "yolox_s_complete_exp"
num_classes = 80
input_size = (640, 640)

# 读取数据根目录（来自 configs/data_config.yaml）
from src.utils.config_loader import get_data_config
_c = get_data_config().get('DATASETS', {})
_coco_root = _c.get('COCO', {}).get('ROOT', None)
if _coco_root is None:
    raise ValueError("请在 configs/data_config.yaml 中设置 DATASETS.COCO.ROOT")

# 调试版 collate（与 debug 中一致，确保变长目标安全）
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

# 数据增强（与 debug 中一致的可调用 transforms）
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

# Trainer 设置
trainer = {
    'epochs': 1,  # 先跑 1 个 epoch 作为可运行示例
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'use_amp': bool(torch.cuda.is_available()),
    # 防止首次完整 COCO 训练显得“卡住”：限制每个 epoch 的步数并增加打印频率
    'max_steps_per_epoch': 50,
    'print_freq': 10,
}

# 模型
model = {
    'class': 'src.models.yolo_head.YOLOBody',
    'params': {
        'num_classes': num_classes,
        'phi': 's',
    }
}

# 训练数据加载器（COCO train2017）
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
    'batch_size': 2,
    'num_workers': 0,
    'shuffle': True,
    'collate_fn': _padded_collate,
    # 限制样本数量以加速演示运行
    'max_samples': 200,
}

# 验证加载器（可选，先省略以减少依赖）
# val_loader = { ... }

# 优化器与调度器
optimizer = {
    'class': 'torch.optim.AdamW',
    'params': {
        'lr': 5e-4,
        'weight_decay': 1e-2,
    }
}

scheduler = {
    'class': 'torch.optim.lr_scheduler.CosineAnnealingLR',
    'params': {
        'T_max': trainer['epochs'],
        'eta_min': 1e-5,
    }
}

# 损失函数和标签分配器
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

# 损失权重调度器（演示 LinearScheduler）
loss_weight_scheduler = {
    'class': 'src.trainer.loss_weight_scheduler.LinearScheduler',
    'params': {
        'start_weights': {'loss_iou': 5.0, 'loss_cls': 1.0, 'loss_obj': 1.0},
        'end_weights': {'loss_iou': 3.0, 'loss_cls': 1.5, 'loss_obj': 1.0},
        'total_epochs': 10,
    }
}

# 回调先留空（项目中暂无具体实现）
callbacks = []

# 汇总配置
config = {
    'trainer': trainer,
    'model': model,
    'train_loader': train_loader,
    # 'val_loader': val_loader,
    'optimizer': optimizer,
    'scheduler': scheduler,
    'loss_fn': loss_fn,
    'loss_weight_scheduler': loss_weight_scheduler,
    'callbacks': callbacks,
}
