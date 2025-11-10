"""
Trainer 核心 (框架)

设计模式：门面模式 (Facade Pattern) + 依赖注入
职责：作为顶层协调器，组合所有组件完成训练流程
"""
from typing import Optional
from .state import TrainerState
from .training_loop import TrainingLoop
from .callback_handler import CallbackHandler
from .checkpoint import CheckpointHandler


class Trainer:
    """
    训练器 - 顶层协调器。
    
    职责：
    - 协调 TrainingLoop、CallbackHandler、TrainerState
    - 管理训练的整体流程
    - 提供简洁的 API 给用户
    
    设计原则：
    - 单一职责：仅负责协调，不包含具体的训练逻辑
    - 依赖注入：所有依赖通过构造函数注入
    - 开闭原则：对扩展开放（通过 Callback），对修改关闭
    """
    
    def __init__(
        self,
        training_loop: TrainingLoop,
        callback_handler: CallbackHandler,
        state: Optional[TrainerState] = None,
        max_epochs: int = 100
    ):
        """
        初始化训练器。
        
        Args:
            training_loop: 训练循环实现
            callback_handler: 回调处理器
            state: 训练状态（如果为 None 则创建新状态）
            max_epochs: 最大训练轮数（存储在 Trainer 中，不在 state 中）
        """
        self.training_loop = training_loop
        self.callback_handler = callback_handler
        
        # 使用传入的状态或创建新状态
        self.state = state if state is not None else TrainerState()
        self.max_epochs = max_epochs

    def train(self):
        """
        执行完整的训练流程。
        
        流程：
        1. 触发 on_train_start
        2. for epoch in range(start, max_epochs):
               a. 触发 on_epoch_start
               b. 执行 training_loop.train_one_epoch()
               c. 更新 state.metrics
               d. 触发 on_epoch_end
               e. 检查是否应该停止 (state.should_stop)
        3. 触发 on_train_end
        """
        # 1. 训练开始
        self.callback_handler.on_train_start(self.state, max_epochs=self.max_epochs)
        
        try:
            # 2. 主训练循环
            for epoch in range(self.state.epoch, self.max_epochs):
                # 更新当前 epoch
                self.state.epoch = epoch
                
                # a. Epoch 开始
                self.callback_handler.on_epoch_start(self.state, training_loop=self.training_loop)
                
                # b. 训练一个 epoch
                # 训练循环应该在内部处理设备
                epoch_metrics = self.training_loop.train_one_epoch(self.state)
                
                # c. 更新指标（已在 training_loop.after_epoch 中更新）
                # state.metrics 已经被 training_loop 更新
                
                # d. Epoch 结束（传递 training_loop 给回调）
                # 传入 training_loop 以便回调（例如 CheckpointSaver）访问模型/优化器状态
                self.callback_handler.on_epoch_end(self.state, metrics=epoch_metrics, training_loop=self.training_loop)
                
                # e. 检查是否应该提前停止
                if self.state.should_stop:
                    print("训练提前停止...")
                    break
        
        except KeyboardInterrupt:
            print("\n训练被用户中断")
            self.state.should_stop = True
        
        except Exception as e:
            print(f"\n训练过程中出现错误: {e}")
            self.state.should_stop = True
            raise
        
        finally:
            # 3. 训练结束（无论正常结束还是异常）
            # 传入 training_loop 以便回调在结束时访问模型/优化器（可选）
            self.callback_handler.on_train_end(self.state, training_loop=self.training_loop)

    def resume(self, checkpoint_path: str):
        """从检查点恢复训练。"""
        print(f"从检查点恢复训练: {checkpoint_path}")
        self.load_checkpoint(checkpoint_path)

    def load_checkpoint(self, filepath: str):
        """
        从检查点文件路径恢复整个训练器的状态。
        """
        checkpoint = CheckpointHandler.load(filepath)
        
        # 恢复模型状态
        if 'model_state_dict' in checkpoint:
            self.training_loop.model.load_state_dict(checkpoint['model_state_dict'])
            print("模型状态已恢复。")
        
        # 恢复优化器状态
        if 'optimizer_state_dict' in checkpoint and self.training_loop.optimizer:
            self.training_loop.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            print("优化器状态已恢复。")
        
        # 恢复学习率调度器状态
        if 'lr_scheduler_state_dict' in checkpoint and self.training_loop.lr_scheduler:
            self.training_loop.lr_scheduler.load_state_dict(checkpoint['lr_scheduler_state_dict'])
            print("学习率调度器状态已恢复。")
        
        # 恢复训练状态 (epoch, global_step)
        if 'trainer_state' in checkpoint:
            self.state.load_state_dict(checkpoint['trainer_state'])
            # 恢复后，epoch 应该从下一个 epoch 开始
            self.state.epoch += 1
            print(f"训练状态已恢复。将从 Epoch {self.state.epoch} 开始。")

    @property
    def model(self):
        """获取训练使用的模型"""
        return self.training_loop.model

    @property
    def optimizer(self):
        """获取优化器"""
        return self.training_loop.optimizer

    @property
    def lr_scheduler(self):
        """获取学习率调度器"""
        return self.training_loop.lr_scheduler

    def get_state(self) -> TrainerState:
        """获取当前训练状态"""
        return self.state
