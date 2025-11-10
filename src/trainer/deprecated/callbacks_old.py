"""
具体的 Callback 实现
"""
from __future__ import annotations
import os
import yaml
from typing import Dict, Any, TYPE_CHECKING

import torch
import torch.nn as nn

from .base import Callback
from src.loader.loader import CheckpointManager
from src.inference.predictor import Predictor
from src.evaluater.mAP import MeanAveragePrecision
from torch.utils.data import DataLoader

if TYPE_CHECKING:
    from .trainer import Trainer

class Logger(Callback):
    """记录训练指标到控制台。"""
    def on_epoch_end(self, trainer: 'Trainer', metrics: Dict[str, Any]):
        epoch_info = f"Epoch {trainer.current_epoch}/{trainer.max_epochs}"
        metrics_info = " | ".join([f"{k}: {v:.4f}" for k, v in metrics.items()])
        print(f"{epoch_info} - {metrics_info}")

class CheckpointSaver(Callback):
    """
    通过 CheckpointManager 在 epoch 结束时保存检查点。
    """
    def __init__(self, manager: CheckpointManager, save_freq: int = 1, best_metric: str = 'mAP@.5', mode: str = 'max'):
        self.manager = manager
        self.save_freq = save_freq
        self.best_metric_name = best_metric
        self.mode = mode
        self.best_metric_val = -float('inf') if mode == 'max' else float('inf')

    def on_epoch_end(self, trainer: 'Trainer', metrics: Dict[str, Any]):
        # 保存最新检查点
        if trainer.current_epoch % self.save_freq == 0:
            self.manager.save(
                state={
                    'epoch': trainer.current_epoch,
                    'model_state_dict': trainer.model.state_dict(),
                    'optimizer_state_dict': trainer.optimizer.state_dict(),
                    'lr_scheduler_state_dict': trainer.lr_scheduler.state_dict() if trainer.lr_scheduler else None,
                    'metrics': metrics
                },
                filename=f"epoch_{trainer.current_epoch}.pth"
            )
            self.manager.save(state=trainer.model.state_dict(), filename="latest.pth")

        # 保存最佳模型
        current_metric = metrics.get(self.best_metric_name)
        if current_metric is not None:
            if (self.mode == 'max' and current_metric > self.best_metric_val) or \
               (self.mode == 'min' and current_metric < self.best_metric_val):
                self.best_metric_val = current_metric
                print(f"New best metric ({self.best_metric_name}: {current_metric:.4f}) found. Saving best model.")
                self.manager.save(state=trainer.model.state_dict(), filename="best_model.pth")

class ConfigSaver(Callback):
    """在训练开始时保存配置文件。"""
    def __init__(self, config: Dict[str, Any], save_dir: str):
        self.config = config
        self.save_dir = save_dir
        os.makedirs(self.save_dir, exist_ok=True)

    def on_train_start(self, trainer: 'Trainer'):
        path = os.path.join(self.save_dir, 'config.yaml')
        with open(path, 'w') as f:
            yaml.dump(self.config, f, default_flow_style=False)
        print(f"Config saved to {path}")

class Evaluator(Callback):
    """
    在每个 epoch 结束时执行评估。
    """
    def __init__(self, predictor: Predictor, mAP_calculator: MeanAveragePrecision, val_loader: DataLoader, device: str):
        self.predictor = predictor
        self.mAP_calculator = mAP_calculator
        self.val_loader = val_loader
        self.device = device

    def on_epoch_end(self, trainer: 'Trainer', metrics: Dict[str, Any]):
        if not self.val_loader:
            return
            
        print("Starting evaluation...")
        self.predictor.model.eval() # 确保模型在评估模式
        self.mAP_calculator.reset()

        for images, targets in self.val_loader:
            images = images.to(self.device)
            targets = targets.to(self.device)
            
            # Predictor 返回后处理过的结果: List[Optional[Tensor]]
            # 每个 Tensor 形状为 [N, 6]: [x1, y1, x2, y2, score, class_id]
            raw_preds = self.predictor(images)
            
            # 转换为 mAP 计算器期望的格式: List[Dict[str, Tensor]]
            preds_formatted = []
            for det in raw_preds:
                if det is None or det.shape[0] == 0:
                    preds_formatted.append({
                        'boxes': torch.empty((0, 4), device=self.device),
                        'scores': torch.empty((0,), device=self.device),
                        'labels': torch.empty((0,), dtype=torch.long, device=self.device)
                    })
                else:
                    preds_formatted.append({
                        'boxes': det[:, :4],  # [x1, y1, x2, y2]
                        'scores': det[:, 4],  # score
                        'labels': det[:, 5].long()  # class_id
                    })
            
            # 转换 targets 格式: [B, max_gt, 5] -> List[Dict[str, Tensor]]
            # targets 格式: [cls_id, cx, cy, w, h] (归一化坐标)
            targets_formatted = []
            for i in range(targets.shape[0]):
                valid_mask = targets[i, :, 0] >= 0  # cls_id >= 0 表示有效
                valid_targets = targets[i][valid_mask]
                
                if valid_targets.shape[0] == 0:
                    targets_formatted.append({
                        'boxes': torch.empty((0, 4), device=self.device),
                        'labels': torch.empty((0,), dtype=torch.long, device=self.device)
                    })
                else:
                    # 转换为 [x1, y1, x2, y2] (像素坐标)
                    # 假设输入图像尺寸为 640x640
                    img_h, img_w = images.shape[2], images.shape[3]
                    cls_ids = valid_targets[:, 0].long()
                    cx = valid_targets[:, 1] * img_w
                    cy = valid_targets[:, 2] * img_h
                    w = valid_targets[:, 3] * img_w
                    h = valid_targets[:, 4] * img_h
                    
                    x1 = cx - w / 2
                    y1 = cy - h / 2
                    x2 = cx + w / 2
                    y2 = cy + h / 2
                    
                    boxes = torch.stack([x1, y1, x2, y2], dim=1)
                    
                    targets_formatted.append({
                        'boxes': boxes,
                        'labels': cls_ids
                    })
            
            # mAP 计算器累积结果
            self.mAP_calculator.update(preds_formatted, targets_formatted)

        # 计算最终 mAP 并更新到 trainer 的指标中
        map_results = self.mAP_calculator.compute()
        trainer.metrics.update(map_results)
        print("Evaluation finished.")
