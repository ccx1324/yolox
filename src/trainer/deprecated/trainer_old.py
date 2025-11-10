"""
训练器 (Trainer) 核心实现
"""
import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from typing import List, Any, Optional

from .base import Callback

class Trainer:
    """
    一个纯粹的训练循环编排器。
    """
    def __init__(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        loss_fn: nn.Module,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        lr_scheduler: Optional[Any] = None,
        callbacks: Optional[List[Callback]] = None,
        max_epochs: int = 100,
        start_epoch: int = 1, # 从构建器接收
        device: str = 'cuda'
    ):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.lr_scheduler = lr_scheduler
        self.callbacks = callbacks or []
        self.max_epochs = max_epochs
        self.device = device
        
        self.current_epoch = start_epoch - 1
        self.current_step = 0
        self.metrics = {} # 用于存储指标，如 loss, mAP 等

    def _dispatch_callback(self, event_name: str, **kwargs):
        """分发事件到所有回调。"""
        for cb in self.callbacks:
            if hasattr(cb, event_name):
                getattr(cb, event_name)(self, **kwargs)

    def _train_one_epoch(self):
        self.model.train()
        total_loss = 0.0
        self._dispatch_callback('on_epoch_start')
        
        for batch_idx, (images, targets) in enumerate(self.train_loader):
            self.current_step += 1
            self._dispatch_callback('on_step_start')
            
            images = images.to(self.device)
            targets = targets.to(self.device)
            
            self.optimizer.zero_grad()
            
            # 模型现在返回原始特征图列表
            fpn_outs = self.model(images)
            
            # 损失函数处理所有逻辑
            loss_dict = self.loss_fn(fpn_outs, targets)
            loss = loss_dict['loss']
            
            loss.backward()
            self.optimizer.step()
            
            # 更新指标
            total_loss += loss.item()
            self.metrics['train_loss'] = total_loss / (batch_idx + 1)
            # 将其他损失分量也添加到指标中
            self.metrics.update({k: v.item() for k, v in loss_dict.items() if k != 'loss'})

            self._dispatch_callback('on_step_end', loss=loss.item())
            
        if self.lr_scheduler:
            self.lr_scheduler.step()

    def train(self):
        self._dispatch_callback('on_train_start')
        for epoch in range(self.current_epoch + 1, self.max_epochs + 1):
            self.current_epoch = epoch
            
            self._train_one_epoch()
            
            # 评估逻辑现在由回调处理
            
            self._dispatch_callback('on_epoch_end', metrics=self.metrics)
            
        self._dispatch_callback('on_train_end', final_metrics=self.metrics)
        print("Training finished.")
