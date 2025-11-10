"""
回调处理器 (框架)

设计模式：观察者模式 (Observer Pattern)
职责：管理所有回调，在适当的时机触发事件
"""
from typing import List
from .base import Callback
from .state import TrainerState


class CallbackHandler:
    """
    回调处理器。
    
    职责：
    - 注册和管理多个回调
    - 在训练的不同阶段触发回调事件
    - 控制回调执行顺序
    
    事件类型：
    - on_train_start: 训练开始时
    - on_train_end: 训练结束时
    - on_epoch_start: 每个 epoch 开始时
    - on_epoch_end: 每个 epoch 结束时
    - on_batch_start: 每个 batch 开始时
    - on_batch_end: 每个 batch 结束时
    """
    
    def __init__(self, callbacks: List[Callback]):
        """
        初始化回调处理器。
        
        Args:
            callbacks: 回调列表，会自动按优先级排序
        """
        self.callbacks = sorted(callbacks or [])
    
    def on_train_start(self, state: TrainerState, **kwargs):
        """
        触发训练开始事件。
        
        遍历所有启用的回调，按优先级顺序调用其 on_train_start 方法。
        如果某个回调抛出异常，记录错误但继续执行其他回调。
        """
        for callback in self.callbacks:
            if callback.enabled:
                try:
                    callback.on_train_start(state, **kwargs)
                except Exception as e:
                    print(f"警告: 回调 {callback.__class__.__name__} 在 on_train_start 中出错: {e}")
    
    def on_train_end(self, state: TrainerState, **kwargs):
        """
        触发训练结束事件。
        
        遍历所有启用的回调，按优先级顺序调用其 on_train_end 方法。
        """
        for callback in self.callbacks:
            if callback.enabled:
                try:
                    callback.on_train_end(state, **kwargs)
                except Exception as e:
                    print(f"警告: 回调 {callback.__class__.__name__} 在 on_train_end 中出错: {e}")
    
    def on_epoch_start(self, state: TrainerState, **kwargs):
        """
        触发 epoch 开始事件。
        
        遍历所有启用的回调，按优先级顺序调用其 on_epoch_start 方法。
        """
        for callback in self.callbacks:
            if callback.enabled:
                try:
                    callback.on_epoch_start(state, **kwargs)
                except Exception as e:
                    print(f"警告: 回调 {callback.__class__.__name__} 在 on_epoch_start 中出错: {e}")
    
    def on_epoch_end(self, state: TrainerState, **kwargs):
        """
        触发 epoch 结束事件。
        
        这是最常用的回调点，用于日志记录、保存检查点、评估等。
        遍历所有启用的回调，按优先级顺序调用其 on_epoch_end 方法。
        """
        for callback in self.callbacks:
            if callback.enabled:
                try:
                    callback.on_epoch_end(state, **kwargs)
                except Exception as e:
                    print(f"警告: 回调 {callback.__class__.__name__} 在 on_epoch_end 中出错: {e}")
    
    def on_batch_start(self, state: TrainerState, **kwargs):
        """
        触发 batch 开始事件。
        
        遍历所有启用的回调，按优先级顺序调用其 on_batch_start 方法。
        """
        for callback in self.callbacks:
            if callback.enabled:
                try:
                    callback.on_batch_start(state, **kwargs)
                except Exception as e:
                    print(f"警告: 回调 {callback.__class__.__name__} 在 on_batch_start 中出错: {e}")
    
    def on_batch_end(self, state: TrainerState, **kwargs):
        """
        触发 batch 结束事件。
        
        遍历所有启用的回调，按优先级顺序调用其 on_batch_end 方法。
        常用于更新进度条、记录批次级指标等。
        """
        for callback in self.callbacks:
            if callback.enabled:
                try:
                    callback.on_batch_end(state, **kwargs)
                except Exception as e:
                    print(f"警告: 回调 {callback.__class__.__name__} 在 on_batch_end 中出错: {e}")
    
    def add_callback(self, callback: Callback):
        """
        动态添加回调。
        
        添加后会重新按优先级排序。
        
        Args:
            callback: 要添加的回调实例
        """
        self.callbacks.append(callback)
        self.callbacks.sort()
    
    def remove_callback(self, callback: Callback):
        """
        移除回调。
        
        Args:
            callback: 要移除的回调实例
        """
        if callback in self.callbacks:
            self.callbacks.remove(callback)
