"""
内置回调实现 (框架)

职责：提供常用的回调实现
"""
from .base import Callback
from .checkpoint import CheckpointHandler
import os


class Logger(Callback):
    """
    日志记录回调。
    
    职责：
    - 在控制台打印训练指标
    - 支持自定义日志格式
    - 可选：写入文件或 TensorBoard
    """
    
    def __init__(self, priority=50, log_interval=1):
        """
        初始化日志记录器。
        
        Args:
            priority: 回调优先级
            log_interval: 日志记录间隔（每 N 个 epoch）
        """
        super().__init__(priority)
        self.log_interval = log_interval
    
    def on_train_start(self, state, **kwargs):
        """训练开始时打印信息"""
        print("=" * 60)
        print("开始训练")
        print("=" * 60)
    
    def on_epoch_end(self, state, **kwargs):
        """Epoch 结束时打印指标"""
        if state.epoch % self.log_interval == 0:
            metrics_str = " | ".join([f"{k}: {v:.4f}" for k, v in state.metrics.items()])
            print(f"Epoch [{state.epoch}] - {metrics_str}")
    
    def on_train_end(self, state, **kwargs):
        """训练结束时打印信息"""
        print("=" * 60)
        print("训练完成")
        print("=" * 60)


class CheckpointSaver(Callback):
    """
    检查点保存回调。
    
    职责：
    - 定期保存模型检查点
    - 保存最佳模型（基于指定指标）
    - 管理检查点文件（保留最近 N 个）
    """
    
    def __init__(self, save_dir, save_interval=1, monitor='loss', mode='min', priority=40):
        """
        初始化检查点保存器。
        
        Args:
            save_dir: 保存目录
            save_interval: 保存间隔（每 N 个 epoch）
            monitor: 监控的指标名称
            mode: 'min' 或 'max'，表示指标越小/越大越好
            priority: 回调优先级
        """
        super().__init__(priority)
        self.save_dir = save_dir
        self.save_interval = save_interval
        self.monitor = monitor
        self.mode = mode
        self.best_value = float('inf') if mode == 'min' else float('-inf')
        
        # 创建检查点处理器
        self.handler = CheckpointHandler()
    
    def on_epoch_end(self, state, **kwargs):
        """Epoch 结束时保存检查点"""
        # 获取训练循环（从 kwargs 或 state）
        training_loop = kwargs.get('training_loop')
        if training_loop is None:
            return
        
        # 定期保存
        if state.epoch % self.save_interval == 0:
            filename = f'checkpoint_epoch_{state.epoch}.pth'
            self._save_checkpoint(training_loop, state, self.save_dir, filename)
            print(f"  ✓ 保存检查点: {os.path.join(self.save_dir, filename)}")
        
        # 保存最佳模型
        if self.monitor in state.metrics:
            current_value = state.metrics[self.monitor]
            is_best = (self.mode == 'min' and current_value < self.best_value) or \
                     (self.mode == 'max' and current_value > self.best_value)
            
            if is_best:
                self.best_value = current_value
                filename = 'best_model.pth'
                self._save_checkpoint(training_loop, state, self.save_dir, filename)
                print(f"  ✓ 保存最佳模型: {os.path.join(self.save_dir, filename)} ({self.monitor}: {current_value:.4f})")
    
    def _save_checkpoint(self, training_loop, state, save_dir, filename):
        """使用 CheckpointHandler 保存检查点到文件"""
        checkpoint = {
            'trainer_state': state.to_dict(),
            'model_state_dict': training_loop.model.state_dict(),
        }
        
        # 保存优化器
        if hasattr(training_loop, 'optimizer'):
            checkpoint['optimizer_state_dict'] = training_loop.optimizer.state_dict()
        
        # 保存学习率调度器
        if hasattr(training_loop, 'lr_scheduler') and training_loop.lr_scheduler is not None:
            checkpoint['lr_scheduler_state_dict'] = training_loop.lr_scheduler.state_dict()
        
        filepath = os.path.join(save_dir, filename)
        self.handler.save(checkpoint, filepath)


class ConfigSaver(Callback):
    """
    配置保存回调。
    
    职责：
    - 在训练开始时保存配置文件
    - 便于重现实验
    """
    
    def __init__(self, config, save_path, priority=70):
        """
        初始化配置保存器。
        
        Args:
            config: 配置字典或对象
            save_path: 保存路径
            priority: 回调优先级
        """
        super().__init__(priority)
        self.config = config
        self.save_path = save_path
    
    def on_train_start(self, state, **kwargs):
        """训练开始时保存配置"""
        import json
        import os
        
        # 创建目录
        os.makedirs(os.path.dirname(self.save_path), exist_ok=True)
        
        # 转换配置为字典
        if hasattr(self.config, '__dict__'):
            config_dict = self.config.__dict__
        else:
            config_dict = self.config
        
        # 保存为 JSON
        with open(self.save_path, 'w', encoding='utf-8') as f:
            json.dump(config_dict, f, indent=2, ensure_ascii=False)
        
        print(f"  ✓ 配置已保存: {self.save_path}")


class Evaluator(Callback):
    """
    模型评估回调。
    
    职责：
    - 在验证集上评估模型
    - 计算 mAP 等指标
    - 可配置评估频率
    """
    pass


class EarlyStopping(Callback):
    """
    早停回调。
    
    职责：
    - 监控指定指标
    - 如果指标不再提升，停止训练
    - 可配置耐心值（patience）
    """
    
    def __init__(self, monitor='loss', patience=10, mode='min', min_delta=0.0, priority=30):
        """
        初始化早停回调。
        
        Args:
            monitor: 监控的指标名称
            patience: 耐心值（多少个 epoch 不改善后停止）
            mode: 'min' 或 'max'
            min_delta: 最小改善量
            priority: 回调优先级
        """
        super().__init__(priority)
        self.monitor = monitor
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        
        self.best_value = float('inf') if mode == 'min' else float('-inf')
        self.wait = 0
    
    def on_epoch_end(self, state, **kwargs):
        """检查是否应该早停"""
        if self.monitor not in state.metrics:
            return
        
        current_value = state.metrics[self.monitor]
        
        # 检查是否有改善
        if self.mode == 'min':
            improved = current_value < (self.best_value - self.min_delta)
        else:
            improved = current_value > (self.best_value + self.min_delta)
        
        if improved:
            self.best_value = current_value
            self.wait = 0
        else:
            self.wait += 1
            if self.wait >= self.patience:
                print(f"\n早停触发: {self.monitor} 在 {self.patience} 个 epoch 内未改善")
                state.should_stop = True


class ProgressBar(Callback):
    """
    进度条回调。
    
    职责：
    - 显示训练进度条
    - 实时显示损失等指标
    - 使用 tqdm 实现
    """
    
    def __init__(self, priority=60):
        """初始化进度条"""
        super().__init__(priority)
        self.pbar = None
    
    def on_train_start(self, state, **kwargs):
        """训练开始时初始化进度条"""
        try:
            from tqdm import tqdm
            max_epochs = kwargs.get('max_epochs', 100)
            self.pbar = tqdm(total=max_epochs, desc="训练进度", unit="epoch")
        except ImportError:
            print("警告: 未安装 tqdm，进度条功能不可用")
    
    def on_epoch_end(self, state, **kwargs):
        """更新进度条"""
        if self.pbar is not None:
            # 更新描述信息
            metrics_str = " | ".join([f"{k}: {v:.4f}" for k, v in state.metrics.items()])
            self.pbar.set_postfix_str(metrics_str)
            self.pbar.update(1)
    
    def on_train_end(self, state, **kwargs):
        """关闭进度条"""
        if self.pbar is not None:
            self.pbar.close()


class LearningRateLogger(Callback):
    """
    学习率记录回调。
    
    职责：
    - 记录每个 epoch 的学习率
    - 便于分析学习率调度
    """
    pass


class MetricTracker(Callback):
    """
    指标追踪回调。
    
    职责：
    - 记录所有训练和验证指标
    - 生成训练曲线图
    - 导出为 CSV 或 JSON
    """
    pass


class GradientMonitor(Callback):
    """
    梯度监控回调。
    
    职责：
    - 监控梯度的范数
    - 检测梯度爆炸/消失
    - 帮助调试训练问题
    """
    pass
