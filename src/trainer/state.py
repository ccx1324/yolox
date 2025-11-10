"""
训练状态管理
"""
from dataclasses import dataclass, field
from typing import Dict, Any, Optional


@dataclass
class TrainerState:
    """
    训练状态的数据类。
    
    职责：仅保存训练过程中的状态信息，不包含任何业务逻辑。
    这使得状态易于序列化、恢复和测试。
    """
    # 训练进度
    epoch: int = 0
    global_step: int = 0
    
    # 指标
    metrics: Dict[str, float] = field(default_factory=dict)
    best_metric_value: Optional[float] = None
    best_metric_name: str = 'mAP@.5'
    
    # 是否应该停止训练（用于早停）
    should_stop: bool = False
    
    def update_metrics(self, new_metrics: Dict[str, float]):
        """更新指标"""
        self.metrics.update(new_metrics)
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典，用于保存检查点"""
        return {
            'epoch': self.epoch,
            'global_step': self.global_step,
            'metrics': self.metrics,
            'best_metric_value': self.best_metric_value,
            'best_metric_name': self.best_metric_name
        }
    
    @classmethod
    def from_dict(cls, state_dict: Dict[str, Any]) -> 'TrainerState':
        """从字典恢复状态"""
        state = cls()
        state.epoch = state_dict.get('epoch', 0)
        state.global_step = state_dict.get('global_step', 0)
        state.metrics = state_dict.get('metrics', {})
        state.best_metric_value = state_dict.get('best_metric_value')
        state.best_metric_name = state_dict.get('best_metric_name', 'mAP@.5')
        return state

    def load_state_dict(self, state_dict: Dict[str, Any]):
        """从字典加载状态，直接修改当前实例。"""
        self.epoch = state_dict.get('epoch', self.epoch)
        self.global_step = state_dict.get('global_step', self.global_step)
        self.metrics = state_dict.get('metrics', self.metrics)
        self.best_metric_value = state_dict.get('best_metric_value', self.best_metric_value)
        self.best_metric_name = state_dict.get('best_metric_name', self.best_metric_name)
