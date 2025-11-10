# -*- coding: utf-8 -*-
# @Time    : 2025/11/2
# @Author  : GitHub Copilot

# 这是一个完整的训练配置示例，展示了如何使用重构后的框架。
# 运行此实验: python tools/train.py --config configs/yolox_s_exp.py

# ==============================================================================
# 基础配置
# ==============================================================================
# 实验名称，用于日志和检查点目录
exp_name = "yolox_s_coco_exp1"

# 类别数量 (例如 COCO 数据集有 80 类)
num_classes = 80

# 输入图像尺寸
input_size = (640, 640)

# ==============================================================================
# Trainer 配置
# ==============================================================================
# trainer 字典包含了训练过程的核心控制参数
trainer = {
    'epochs': 300,
    'device': 'cuda',  # 'cuda' 或 'cpu'
    'use_amp': True,   # 启用自动混合精度训练 (AMP)
}

# ==============================================================================
# 模型配置 (Model)
# ==============================================================================
model = {
    'class': 'src.models.yolo_head.YOLOBody',
    'params': {
        'num_classes': num_classes,
        'phi': 's',  # 's' for YOLOX-S, 'm', 'l', 'x', 'tiny', 'nano'
    },
    # (可选) 加载预训练权重
    # 'pretrained': 'path/to/pretrained_weights.pth',
}

# ==============================================================================
# 数据加载器配置 (Dataloaders)
# ==============================================================================
# 注意：这里的 'dataset' 部分通常需要用户根据自己的数据格式进行定义。
# 以下是一个示例结构。

train_loader = {
    'dataset': {
        'class': 'src.data.data_loader.YoloDataset',
        'params': {
            'dataset_path': './data/coco/train2017',
            'img_size': input_size,
            'is_train': True,
            # ... 其他数据增强参数
        }
    },
    'batch_size': 16,
    'num_workers': 4,
    'shuffle': True,
    'pin_memory': True,
}

val_loader = {
    'dataset': {
        'class': 'src.data.data_loader.YoloDataset',
        'params': {
            'dataset_path': './data/coco/val2017',
            'img_size': input_size,
            'is_train': False,
        }
    },
    'batch_size': 16,
    'num_workers': 4,
    'shuffle': False,
    'pin_memory': True,
}

# ==============================================================================
# 优化器与学习率调度器 (Optimizer & LR Scheduler)
# ==============================================================================
optimizer = {
    'class': 'torch.optim.AdamW',
    'params': {
        'lr': 1e-3,
        'weight_decay': 5e-4,
    }
}

# 使用余弦退火学习率调度器
scheduler = {
    'class': 'torch.optim.lr_scheduler.CosineAnnealingLR',
    'params': {
        'T_max': trainer['epochs'],
        'eta_min': 1e-5,
    }
}

# ==============================================================================
# 损失函数与标签分配 (Loss & Label Assigner)
# ==============================================================================
loss_fn = {
    'class': 'src.evaluater.loss.YOLOXLoss',
    'params': {
        'num_classes': num_classes,
        'strides': [8, 16, 32],
        # 嵌套定义标签分配器
        'label_assigner': {
            'class': 'src.evaluater.label_assigner.SimOTAAssigner',
            'params': {
                'num_classes': num_classes,
                'center_radius': 2.5,
            }
        }
    }
}

# ==============================================================================
# (新功能) 损失权重调度器 (Loss Weight Scheduler)
# ==============================================================================
# 在训练的不同阶段为不同的损失分量（'loss_cls', 'loss_iou', 'loss_obj'）分配不同权重
loss_weight_scheduler = {
    # 使用线性调度器
    'class': 'src.trainer.loss_weight_scheduler.LinearScheduler',
    'params': {
        # 在前 20 个 epoch，iou 损失的权重从 5.0 线性降低到 3.0
        'start_weights': {'loss_iou': 5.0, 'loss_cls': 1.0},
        'end_weights': {'loss_iou': 3.0, 'loss_cls': 1.5},
        'total_epochs': 20, # 只在前 20 个 epoch 进行调度
    }
}

# ==============================================================================
# 回调配置 (Callbacks)
# ==============================================================================
# 回调会按照 priority 从小到大的顺序执行
callbacks = [
    # 1. 日志记录器 (低优先级，先执行)
    {
        'class': 'src.trainer.callbacks.Logger',
        'params': {
            'log_dir': f"outputs/logs/{exp_name}",
            'log_interval': 50, # 每 50 个 batch 打印一次日志
        },
        'priority': 10,
    },
    # 2. 检查点保存器
    {
        'class': 'src.trainer.callbacks.CheckpointSaver',
        'params': {
            'save_dir': f"outputs/checkpoints/{exp_name}",
            'save_interval': 5,  # 每 5 个 epoch 保存一次
            'monitor': 'val_loss', # 监控验证集损失
            'mode': 'min',         # 模式为最小化
            'save_best_only': True,# 只保存最佳模型
        },
        'priority': 60,
    },
    # 3. 早停机制 (高优先级，在其他回调之后检查)
    {
        'class': 'src.trainer.callbacks.EarlyStopping',
        'params': {
            'monitor': 'val_loss',
            'patience': 30, # 如果验证集损失连续 30 个 epoch 没有改善，则停止训练
            'mode': 'min',
        },
        'priority': 80,
    },
    # 4. 进度条
    {
        'class': 'src.trainer.callbacks.ProgressBar',
        'params': {},
        'priority': 90, # 最高优先级，最后执行以确保显示所有信息
    }
]

# ==============================================================================
# 将所有配置组件组合成一个字典
# ==============================================================================
config = {
    'trainer': trainer,
    'model': model,
    'train_loader': train_loader,
    'val_loader': val_loader,
    'optimizer': optimizer,
    'scheduler': scheduler,
    'loss_fn': loss_fn,
    'loss_weight_scheduler': loss_weight_scheduler,
    'callbacks': callbacks,
}