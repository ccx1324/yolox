"""
Callback 基类

设计模式：观察者模式 (Observer Pattern)
职责：定义回调的标准接口，解耦训练逻辑和扩展功能
"""
from abc import ABC
from typing import Dict, Any, TYPE_CHECKING

if TYPE_CHECKING:
    from .state import TrainerState


class Callback(ABC):
    """
    回调基类 - 所有回调的接口定义。
    
    职责：
    - 定义训练生命周期中的事件钩子
    - 子类可以选择性地重写感兴趣的事件
    - 提供优先级控制（用于排序回调执行顺序）
    
    生命周期事件（按调用顺序）：
    1. on_train_start - 训练开始前（调用一次）
    2. on_epoch_start - 每个 epoch 开始前
    3. on_batch_start - 每个 batch 开始前
    4. on_batch_end - 每个 batch 结束后
    5. on_epoch_end - 每个 epoch 结束后
    6. on_train_end - 训练结束后（调用一次）
    
    参数说明：
    - state: TrainerState - 训练状态对象
    - kwargs: 额外的参数（如 metrics, loss 等）
    
    使用示例：
    ```python
    class MyCallback(Callback):
        def on_epoch_end(self, state, **kwargs):
            print(f"Epoch {state.epoch} finished")
    ```
    
    Attributes:
        priority (int): 回调的优先级，数值越小越先执行（默认为 50）
        enabled (bool): 是否启用此回调（默认为 True）
    """
    
    def __init__(self, priority: int = 50):
        """
        初始化回调。
        
        Args:
            priority: 回调优先级，数值越小越先执行。
                     内置回调使用的优先级范围：
                     - 0-20: 系统级回调（如配置保存）
                     - 21-40: 日志和监控回调
                     - 41-60: 检查点和评估回调
                     - 61-80: 用户自定义回调
                     - 81-100: 清理和通知回调
        """
        self.priority = priority
        self.enabled = True
    
    def enable(self):
        """启用此回调"""
        self.enabled = True
    
    def disable(self):
        """禁用此回调"""
        self.enabled = False
    
    def on_train_start(self, state: 'TrainerState', **kwargs):
        """
        训练开始时调用。
        
        用于：
        - 初始化回调所需的资源
        - 准备日志、文件等
        - 保存初始配置
        
        Args:
            state: 训练状态
            **kwargs: 额外参数，可能包含：
                - trainer: Trainer 实例（如果需要访问训练器）
        """
        pass
    
    def on_train_end(self, state: 'TrainerState', **kwargs):
        """
        训练结束时调用。
        
        用于：
        - 清理资源
        - 保存最终结果
        - 发送通知
        
        Args:
            state: 训练状态
            **kwargs: 额外参数，可能包含：
                - trainer: Trainer 实例
        """
        pass
    
    def on_epoch_start(self, state: 'TrainerState', **kwargs):
        """
        每个 epoch 开始时调用。
        
        用于：
        - 重置 epoch 级别的统计
        - 调整学习率等超参数
        
        Args:
            state: 训练状态
            **kwargs: 额外参数
        """
        pass
    
    def on_epoch_end(self, state: 'TrainerState', **kwargs):
        """
        每个 epoch 结束时调用。
        
        这是最常用的钩子，用于：
        - 打印日志
        - 保存检查点
        - 评估模型
        - 更新最佳指标
        
        Args:
            state: 训练状态
            **kwargs: 额外参数，可能包含：
                - trainer: Trainer 实例
                - epoch_metrics: 本 epoch 的指标字典
        """
        pass
    
    def on_batch_start(self, state: 'TrainerState', **kwargs):
        """
        每个 batch 开始时调用。
        
        用于：
        - 批次级别的数据预处理
        - 监控内存使用
        
        Args:
            state: 训练状态
            **kwargs: 额外参数，可能包含：
                - batch_idx: 当前 batch 索引
                - batch: 当前批次数据
        """
        pass
    
    def on_batch_end(self, state: 'TrainerState', **kwargs):
        """
        每个 batch 结束后调用。
        
        用于：
        - 记录批次级别的指标
        - 更新进度条
        - 监控梯度
        
        Args:
            state: 训练状态
            **kwargs: 额外参数，可能包含：
                - batch_idx: 当前 batch 索引
                - batch_metrics: 本批次的指标字典
                - loss: 当前批次的损失值
        """
        pass
    
    def __lt__(self, other: 'Callback') -> bool:
        """
        定义回调的比较方法，用于按优先级排序。
        优先级数值越小越先执行。
        """
        return self.priority < other.priority
    
    def __repr__(self) -> str:
        """返回回调的字符串表示"""
        return f"{self.__class__.__name__}(priority={self.priority}, enabled={self.enabled})"
