"""
Trainer 模块 - 基于设计模式的训练框架

架构组件：
- TrainerState: 训练状态管理
- TrainingLoop: 训练循环策略
- Callback: 回调系统
- CallbackHandler: 回调处理器
- Trainer: 训练协调器
- TrainerBuilder: 训练器构建器
"""

# 核心组件
from .base import Callback
from .state import TrainerState
from .training_loop import (
    TrainingLoop,
    StandardTrainingLoop,
)
    # MixedPrecisionTrainingLoop 已合并到 StandardTrainingLoop，保留兼容别名

# 为向后兼容性提供别名（外部仍然可以 import MixedPrecisionTrainingLoop）
MixedPrecisionTrainingLoop = StandardTrainingLoop
from .callback_handler import CallbackHandler
from .trainer import Trainer
from .builder import TrainerBuilder

# 内置回调（框架）
from .callbacks import (
    Logger,
    CheckpointSaver,
    ConfigSaver,
    Evaluator,
    EarlyStopping,
    ProgressBar,
    LearningRateLogger,
    MetricTracker,
    GradientMonitor
)

__all__ = [
    # 核心组件
    "Callback",
    "TrainerState",
    "TrainingLoop",
    "StandardTrainingLoop",
    "MixedPrecisionTrainingLoop",
    "CallbackHandler",
    "Trainer",
    "TrainerBuilder",
    
    # 内置回调
    "Logger",
    "CheckpointSaver",
    "ConfigSaver",
    "Evaluator",
    "EarlyStopping",
    "ProgressBar",
    "LearningRateLogger",
    "MetricTracker",
    "GradientMonitor",
]
