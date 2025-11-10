# -*- coding: utf-8 -*-
# @Time    : 2025/11/2
# @Author  : GitHub Copilot
import sys
import os
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

# 确保 tests 运行时可以通过 `from src...` 导入
# 将项目根目录添加到 sys.path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

@pytest.fixture
def minimal_valid_config():
    """提供一个最小化的、格式完全正确的配置字典，用于测试。"""
    config = {
        'model': {
            'class': 'src.models.yolo_head.YOLOBody',
            'params': {'num_classes': 5, 'phi': 'tiny'}
        },
        'optimizer': {
            'class': 'torch.optim.Adam',
            'params': {'lr': 0.001}
        },
        'loss_fn': {
            'class': 'src.evaluater.loss.YOLOXLoss',
            'params': {
                'num_classes': 5,
                # 新增：嵌套的 label_assigner 配置
                'label_assigner': {
                    'class': 'src.evaluater.label_assigner.SimOTAAssigner',
                    'params': {'num_classes': 5}
                }
            }
        },
        'scheduler': {
            'class': 'torch.optim.lr_scheduler.StepLR',
            'params': {'step_size': 1}
        },
        'trainer': {
            'epochs': 2,
            'device': 'cuda' if torch.cuda.is_available() else 'cpu',
            'use_amp': False  # 默认禁用 AMP
        },
        # 直接传入实例，而不是配置字典
        'train_loader': DataLoader(TensorDataset(torch.randn(4, 3, 32, 32), torch.randn(4, 5, 5)), batch_size=2),
        'val_loader': DataLoader(TensorDataset(torch.randn(2, 3, 32, 32), torch.randn(2, 5, 5)), batch_size=2),
    }
    return config