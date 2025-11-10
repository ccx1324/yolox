# -*- coding: utf-8 -*-
# @Time    : 2025/11/2
# @Author  : GitHub Copilot

import sys
from pathlib import Path

# 将项目根目录添加到 Python 路径中
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

import os
from src.trainer.builder import TrainerBuilder
from src.utils.config_loader import get_data_config
from src.data.data_augment import (
    ComposeTransforms,
    ResizeTransform,
    RandomFlipTransform,
    BoxFormatTransform,
    ToTensorTransform,
    NormalizeTransform,
)

# 简单的调试版 collate 函数（与项目内 PaddedCollate 思路一致）
def _debug_padded_collate(batch):
    import torch
    images, targets = zip(*batch)
    # pad images to max H,W
    max_h = max(img.shape[1] for img in images)
    max_w = max(img.shape[2] for img in images)
    bsz = len(images)
    c = images[0].shape[0]
    device = images[0].device
    dtype = images[0].dtype
    padded_images = torch.zeros((bsz, c, max_h, max_w), dtype=dtype, device=device)
    for i, img in enumerate(images):
        _, h, w = img.shape
        padded_images[i, :, :h, :w] = img

    # pad targets to (B, max_gt, 5) with -1
    max_num = 0
    for t in targets:
        boxes = t.get('boxes')
        if boxes is None:
            continue
        n = int(boxes.shape[0]) if hasattr(boxes, 'shape') else len(boxes)
        max_num = max(max_num, n)

    if max_num == 0:
        padded_targets = torch.full((bsz, 1, 5), -1.0, dtype=torch.float32, device=device)
    else:
        padded_targets = torch.full((bsz, max_num, 5), -1.0, dtype=torch.float32, device=device)
        for i, t in enumerate(targets):
            boxes = t.get('boxes')
            labels = t.get('labels')
            if boxes is None or (hasattr(boxes, 'shape') and boxes.shape[0] == 0):
                continue
            boxes_t = boxes if isinstance(boxes, torch.Tensor) else torch.tensor(boxes, dtype=torch.float32)
            labels_t = labels if isinstance(labels, torch.Tensor) else torch.tensor(labels, dtype=torch.float32)
            n = boxes_t.shape[0]
            padded_targets[i, :n, 0] = labels_t.float()
            padded_targets[i, :n, 1:5] = boxes_t.float()

    return padded_images, padded_targets

def main():
    """
    调试脚本第一步：仅构建模型。
    """
    print("🚀 [调试步骤 3/5] ：加入损失与优化器并跑一个训练步")

    # --- 从 data_config.yaml 加载数据集的根路径 ---
    data_cfg = get_data_config().get('DATASETS', {})
    coco_root = data_cfg.get('COCO', {}).get('ROOT')
    if not coco_root:
        raise ValueError("在 data_config.yaml 中未找到 COCO 数据集的根目录 (ROOT)")

    # 预先构建 transforms 实例（避免把 dict 传给 Dataset 内部）
    transforms_inst = ComposeTransforms([
        ResizeTransform(target_size=(640, 640), letterbox=True),
        RandomFlipTransform(p=0.5),
        BoxFormatTransform(in_fmt='xyxy', out_fmt='cxcywh'),
        ToTensorTransform(),
        NormalizeTransform(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # --- 真实的 train_loader 配置，并加入了 transforms ---
    debug_config = {
        'model': {
            'class': 'src.models.yolo_head.YOLOBody',
            'params': {
                'num_classes': 80,
                'phi': 's',
            },
        },
        'train_loader': {
            'dataset': {
                'class': 'src.data.dataloading.COCODataset',
                'params': {
                    # 使用从 yaml 加载的路径
                    'data_dir': coco_root,
                    'name': 'train2017',
                    'img_size': (640, 640),
                    # 传入可调用的 transforms 实例
                    'transforms': transforms_inst,
                }
            },
            'batch_size': 2, # 使用小批量以加快调试
            'num_workers': 0, # 在 Windows 上调试时，0 通常更稳定
            'shuffle': True,
            # 使用调试版 collate 防止可变长目标导致默认 collate 失败
            'collate_fn': _debug_padded_collate,
        },
        # --- 实际可用的优化器与损失函数 ---
        'optimizer': {
            'class': 'torch.optim.AdamW',
            'params': {
                'lr': 5e-4,
                'weight_decay': 1e-2,
            }
        },
        'loss_fn': {
            'class': 'src.evaluater.loss.YOLOXLoss',
            'params': {
                'num_classes': 80,
                'strides': [8, 16, 32],
                'label_assigner': {
                    'class': 'src.evaluater.label_assigner.SimOTAAssigner',
                    'params': {
                        'num_classes': 80
                    }
                }
            }
        },
        'trainer': {
            'device': 'cuda' if __import__('torch').cuda.is_available() else 'cpu',
            'use_amp': False,
            'epochs': 1,
        }
    }

    try:
        print("🛠️  正在初始化 TrainerBuilder...")
        builder = TrainerBuilder(debug_config)
        # 设定设备，避免 model.to(None) 的情况
        builder.device = builder._get_device()

        print("📦 正在构建模型...")
        # 我们不调用 builder.build()，而是直接调用内部方法来单独测试
        model = builder._build_model()

        print("\n✅ 模型构建成功！")
        print("模型结构摘要:")
        print(model)

        print("📦 正在构建数据加载器...")
        builder._build_dataloaders()
        train_loader = builder.train_loader

        print("\n✅ 数据加载器构建成功！")
        # --- 从数据加载器中取一个批次来验证 ---
        print("📦 正在从数据加载器中取出一个批次...")
        images, targets = next(iter(train_loader))
        print("\n✅ 批次数据获取成功！")
        print(f"图像批次尺寸: {images.shape}")
        print(f"目标批次尺寸: {targets.shape}")

        # --- 构建损失函数与优化器 ---
        print("\n⚙️  正在构建损失函数与优化器...")
        builder._build_loss_fn()
        builder._build_optimizer()

        # --- 构建训练循环，并执行一个训练步 ---
        print("🏃 正在构建训练循环并执行一个训练步...")
        training_loop = builder._build_training_loop()

        from src.trainer.state import TrainerState
        state = TrainerState(epoch=0, global_step=0)
        metrics = training_loop.train_step((images, targets), state)
        print("\n✅ 单步训练完成！")
        print("训练指标:")
        for k, v in metrics.items():
            try:
                print(f"  - {k}: {float(v):.6f}")
            except Exception:
                print(f"  - {k}: {v}")

    except Exception as e:
        print(f"\n❌ 在构建模型时发生错误: {e}")
        # 打印更详细的追溯信息
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
