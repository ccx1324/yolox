"""
训练器构建器 (TrainerBuilder)
"""
import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from typing import List, Dict, Any, Optional

from src.loader.loader import CheckpointManager
from src.inference.predictor import Predictor
from src.evaluater.mAP import MeanAveragePrecision
from src.models import create_yolox_model
from src.evaluater import YOLOXLoss

from .trainer import Trainer
from .base import Callback
from .callbacks import Logger, ConfigSaver, CheckpointSaver, Evaluator

class TrainerBuilder:
    """
    根据配置字典构建一个完整的 Trainer 实例及其所有依赖项。
    """
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.loaded_state = {}
        
        # 初始化核心组件
        self.model: Optional[nn.Module] = None
        self.optimizer: Optional[Optimizer] = None
        self.loss_fn: Optional[nn.Module] = None
        self.lr_scheduler: Optional[Any] = None
        self.train_loader: Optional[DataLoader] = None
        self.val_loader: Optional[DataLoader] = None
        self.callbacks: List[Callback] = []
        
        # 初始化管理器
        self.checkpoint_manager = CheckpointManager(self.config.get('CHECKPOINT', {}).get('save_dir', 'checkpoints'))

    def build(self) -> Trainer:
        # 如果指定了 resume_path，则加载状态
        resume_path = self.config.get('TRAINER', {}).get('resume_path')
        if resume_path:
            # 注意：加载需要模型和优化器实例来恢复其状态
            # 因此，我们先创建实例，然后加载状态
            print(f"Resuming training from {resume_path}")

        # 按顺序构建所有组件
        self._build_model()
        self._build_optimizer()
        self._build_loss_fn()
        self._build_lr_scheduler()
        self._build_dataloaders()
        
        # 如果需要，加载检查点
        if resume_path:
            self.loaded_state = self.checkpoint_manager.load(
                filename=resume_path,
                model=self.model,
                optimizer=self.optimizer
            )
            if self.lr_scheduler and self.loaded_state.get('lr_scheduler_state_dict'):
                self.lr_scheduler.load_state_dict(self.loaded_state['lr_scheduler_state_dict'])

        self._build_callbacks()

        # 创建 Trainer 实例
        start_epoch = self.loaded_state.get('epoch', 0) + 1
        
        return Trainer(
            model=self.model,
            optimizer=self.optimizer,
            loss_fn=self.loss_fn,
            train_loader=self.train_loader,
            val_loader=self.val_loader,
            lr_scheduler=self.lr_scheduler,
            callbacks=self.callbacks,
            max_epochs=self.config.get('TRAINER', {}).get('max_epochs', 100),
            start_epoch=start_epoch,
            device=self.config.get('TRAINER', {}).get('device', 'cuda')
        )

    def _build_model(self):
        model_config = self.config['MODEL']
        self.model = create_yolox_model(
            model_name=model_config['name'],
            num_classes=model_config['num_classes'],
            pretrained=model_config.get('pretrained', False)
        )

    def _build_optimizer(self):
        optim_config = self.config['OPTIMIZER']
        if optim_config['name'] == 'Adam':
            self.optimizer = torch.optim.Adam(
                self.model.parameters(),
                lr=optim_config['lr'],
                weight_decay=optim_config.get('weight_decay', 0)
            )
        # 可以添加其他优化器，如 SGD

    def _build_loss_fn(self):
        self.loss_fn = YOLOXLoss(num_classes=self.config['MODEL']['num_classes'])

    def _build_lr_scheduler(self):
        scheduler_config = self.config.get('LR_SCHEDULER')
        if scheduler_config and scheduler_config['name'] == 'StepLR':
            self.lr_scheduler = torch.optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=scheduler_config['step_size'],
                gamma=scheduler_config.get('gamma', 0.1)
            )

    def _build_dataloaders(self):
        # 这里应该是构建 DataLoader 的逻辑
        # 框架代码，需要具体实现
        print("Warning: _build_dataloaders() is not implemented.")
        # self.train_loader = create_dataloader(...)
        # self.val_loader = create_dataloader(...)
        pass

    def _build_callbacks(self):
        device = self.config.get('TRAINER', {}).get('device', 'cuda')
        
        # 1. Predictor 和 mAP 计算器
        predictor = Predictor(
            model=self.model,
            conf_thresh=self.config.get('PREDICTOR', {}).get('conf_thresh', 0.01),
            nms_thresh=self.config.get('PREDICTOR', {}).get('nms_thresh', 0.65),
            device=device
        )
        map_calculator = MeanAveragePrecision(
            num_classes=self.config['MODEL']['num_classes']
        )
        
        # 2. 添加内置回调
        self.callbacks.append(Logger())
        self.callbacks.append(ConfigSaver(config=self.config, save_dir=self.checkpoint_manager.save_dir))
        
        checkpoint_config = self.config.get('CHECKPOINT', {}).copy()
        checkpoint_config.pop('save_dir', None) # 移除不属于 CheckpointSaver 的参数
        self.callbacks.append(
            CheckpointSaver(
                manager=self.checkpoint_manager,
                **checkpoint_config
            )
        )
        if self.val_loader:
            self.callbacks.append(Evaluator(predictor, map_calculator, self.val_loader, device))

        # 3. 添加来自配置文件的自定义回调
        # ...
        pass
