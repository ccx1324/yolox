"""
TrainerBuilder

设计模式：建造者模式 (Builder Pattern)
职责：根据配置构建完整的 Trainer 对象及其所有依赖
"""
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from typing import Dict, Any, Optional, List
from pathlib import Path
import importlib

from .trainer import Trainer
from .training_loop import TrainingLoop, StandardTrainingLoop
from .callback_handler import CallbackHandler
from .base import Callback
from .state import TrainerState
from .loss_weight_scheduler import LossWeightScheduler


# 人类可读的组件名称映射，用于更友好的错误消息
HUMAN_NAMES = {
    'model': '模型',
    'optimizer': '优化器',
    'loss_fn': '损失函数',
    'scheduler': '学习率调度器',
    'callback': '回调',
    'loss_weight_scheduler': '损失权重调度器',
}


def _import_class(class_path: str):
    """
    动态地从字符串路径导入一个类。
    例如: "torch.optim.Adam" -> <class 'torch.optim.adam.Adam'>
    """
    module_path, class_name = class_path.rsplit('.', 1)
    try:
        module = importlib.import_module(module_path)
        return getattr(module, class_name)
    except (ImportError, AttributeError) as e:
        raise ImportError(f"无法从路径 '{class_path}' 导入类") from e


class TrainerBuilder:
    """
    训练器构建器 - 负责组装复杂的 Trainer 对象。
    
    职责：
    - 根据配置字典构建所有组件
    - 处理组件之间的依赖关系
    - 提供流畅的构建 API
    
    构建流程：
    1. 解析配置
    2. 构建模型
    3. 构建优化器
    4. 构建损失函数
    5. 构建数据加载器
    6. 构建 TrainingLoop
    7. 构建 Callbacks
    8. 构建 CallbackHandler
    9. 组装 Trainer
    
    使用示例：
    ```python
    config = {...}
    builder = TrainerBuilder(config)
    trainer = builder.build()
    trainer.train()
    ```
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化构建器。
        
        Args:
            config: 配置字典，包含所有训练相关的配置。
                   必需字段：
                   - model: 模型配置或实例
                   - optimizer: 优化器配置
                   - loss_fn: 损失函数配置或实例
                   - train_loader: 训练数据加载器配置或实例
                   可选字段：
                   - val_loader: 验证数据加载器
                   - lr_scheduler: 学习率调度器配置
                   - training_loop: 训练循环类型 ('standard', 'mixed_precision')
                   - callbacks: 回调配置列表
                   - max_epochs: 最大训练轮数
                   - device: 训练设备
                   - resume: 恢复训练的检查点路径
        """
        self.config = config
        
        # 验证必需配置
        self._validate_config()
        
        # 组件占位符
        self.model = None
        self.optimizer = None
        self.loss_fn = None
        self.train_loader = None
        self.val_loader = None
        self.lr_scheduler = None
        self.loss_weight_scheduler = None
        self.training_loop = None
        self.callbacks: List[Callback] = []
        self.callback_handler = None
        self.device = None
        
    def _validate_config(self):
        """验证配置的必需字段"""
        required_fields = ['model', 'optimizer', 'loss_fn', 'train_loader']
        missing_fields = [field for field in required_fields if field not in self.config]
        
        if missing_fields:
            raise ValueError(f"配置缺少必需字段: {missing_fields}")

    def _build_component(self, config: Any, name: str, **extra_params) -> Any:
        """
        通用的组件构建方法。

        Args:
            config: 组件的配置（可以是实例、类、字典或 None）。
            name: 组件的名称（用于错误信息）。
            **extra_params: 额外的构造参数（例如，为优化器传入 model.parameters()）。

        Returns:
            Any: 构建好的组件实例。
        """
        if config is None:
            return None

        # 如果已经是实例，直接返回
        if not isinstance(config, (dict, type)):
            return config

        # 如果是类，直接实例化
        if isinstance(config, type):
            return config(**extra_params)

        # 如果是字典配置
        if isinstance(config, dict):
            cls_path = config.get('class')
            if not cls_path:
                human = HUMAN_NAMES.get(name, name)
                raise ValueError(f"{human}配置必须包含 'class' 字段或直接传入实例/类")

            component_class = _import_class(cls_path)
            params = config.get('params', {})

            # 递归构建嵌套的参数
            for key, value in params.items():
                if isinstance(value, dict) and 'class' in value:
                    params[key] = self._build_component(value, f"{name}的参数'{key}'")
            
            # 合并额外参数
            params.update(extra_params)

            return component_class(**params)

        raise ValueError(f"不支持的 {name} 配置类型: {type(config)}")
    
    def build(self) -> Trainer:
        """
        构建完整的 Trainer。
        
        按照依赖顺序构建所有组件，最后组装成 Trainer。
        
        Returns:
            Trainer: 完整配置的训练器实例
        
        Raises:
            ValueError: 如果配置不正确
            RuntimeError: 如果构建过程失败
        """
        try:
            # 1. 设置设备
            self.device = self._get_device()
            
            # 2. 构建模型、损失函数等
            self.model = self._build_component(self.config['model'], "model").to(self.device)
            self.loss_fn = self._build_component(self.config['loss_fn'], "loss_fn")
            self.optimizer = self._build_component(self.config['optimizer'], "optimizer", params=self.model.parameters())
            self.lr_scheduler = self._build_component(self.config.get('scheduler'), "scheduler", optimizer=self.optimizer)
            self.loss_weight_scheduler = self._build_loss_weight_scheduler()

            # 3. 构建数据加载器
            self._build_dataloaders()
            
            # 4. 构建训练循环
            self.training_loop = self._build_training_loop()
            
            # 5. 构建回调
            self.callbacks = self._build_callbacks()
            
            # 6. 构建回调处理器
            self.callback_handler = self._build_callback_handler()
            
            # 7. 创建初始状态
            state = self._create_initial_state()
            
            # 8. 如果需要恢复训练，加载检查点
            if self.config.get('resume'):
                state = self._load_checkpoint_if_resume(state)
            
            # 9. 组装 Trainer
            trainer_config = self.config.get('trainer', {})
            max_epochs = trainer_config.get('epochs', 100)
            trainer = Trainer(
                training_loop=self.training_loop,
                callback_handler=self.callback_handler,
                state=state,
                max_epochs=max_epochs
            )
            
            return trainer
            
        except Exception as e:
            raise RuntimeError(f"构建 Trainer 失败: {e}") from e
    
    def _get_device(self) -> torch.device:
        """获取训练设备"""
        # 优先从 trainer 配置中获取 device，然后是顶层配置
        trainer_config = self.config.get('trainer', {})
        device_str = trainer_config.get('device', self.config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))
        return torch.device(device_str)
    
    def _create_initial_state(self) -> TrainerState:
        """
        创建初始训练状态。
        
        注意: max_epochs 和 max_steps 存储在 Trainer 配置中,不在 TrainerState 中。
        TrainerState 只记录当前的 epoch 和 global_step。
        """
        return TrainerState(
            epoch=0,
            global_step=0
        )
    
    def _build_model(self):
        """
        构建模型并加载预训练权重。
        此方法已被 _build_component 取代，但保留用于加载预训练权重的逻辑。
        """
        self.model = self._build_component(self.config['model'], "model").to(self.device)
        
        model_config = self.config['model']
        if isinstance(model_config, dict) and 'pretrained' in model_config:
            pretrained_path = model_config['pretrained']
            if isinstance(pretrained_path, (str, Path)) and Path(pretrained_path).exists():
                from .checkpoint import CheckpointHandler # 延迟导入
                handler = CheckpointHandler()
                checkpoint = handler.load(pretrained_path)
                model_state_dict = handler.extract_model_state_dict(checkpoint)
                if model_state_dict:
                    self.model.load_state_dict(model_state_dict, strict=False)

    def _build_optimizer(self):
        """构建优化器。"""
        self.optimizer = self._build_component(
            self.config['optimizer'], 
            "optimizer", 
            params=self.model.parameters()
        )

    def _build_loss_fn(self):
        """构建损失函数。"""
        self.loss_fn = self._build_component(self.config['loss_fn'], "loss_fn")

    def _build_lr_scheduler(self):
        """构建学习率调度器（可选）。"""
        scheduler_config = self.config.get('scheduler')
        if scheduler_config:
            self.lr_scheduler = self._build_component(
                scheduler_config, 
                "scheduler", 
                optimizer=self.optimizer
            )
        else:
            self.lr_scheduler = None

    def _build_loss_weight_scheduler(self) -> Optional[LossWeightScheduler]:
        """构建损失权重调度器（可选）。"""
        scheduler_config = self.config.get('loss_weight_scheduler')
        if not scheduler_config:
            return None

        # 损失函数的名称列表需要从 loss_fn 中获取
        # 假设 loss_fn 有一个 `get_loss_names` 方法
        if hasattr(self.loss_fn, 'loss_names'):
            loss_names = self.loss_fn.loss_names
        else:
            # 如果没有，我们可能需要一个默认或从配置中读取
            # 这里我们假设如果调度器存在，loss_fn 必须提供 loss_names
            raise ValueError("损失函数必须具有 'loss_names' 属性才能使用损失权重调度器")

        return self._build_component(
            scheduler_config,
            "loss_weight_scheduler",
            loss_names=loss_names
        )

    def _build_dataloaders(self):
        """
        构建数据加载器。
        
        支持两种方式：
        1. 直接传入 DataLoader 实例
        2. 传入配置字典（dataset + dataloader params）
        """
        # 构建训练数据加载器
        train_loader_config = self.config['train_loader']
        
        if isinstance(train_loader_config, DataLoader):
            self.train_loader = train_loader_config
        elif isinstance(train_loader_config, dict):
            self.train_loader = self._create_dataloader(train_loader_config)
        else:
            raise ValueError(f"不支持的训练数据加载器配置类型: {type(train_loader_config)}")
        
        # 构建验证数据加载器（可选）
        val_loader_config = self.config.get('val_loader')

        if val_loader_config is None:
            self.val_loader = None
        elif isinstance(val_loader_config, DataLoader):
            self.val_loader = val_loader_config
        elif isinstance(val_loader_config, dict):
            self.val_loader = self._create_dataloader(val_loader_config)
        else:
            raise ValueError(f"不支持的验证数据加载器配置类型: {type(val_loader_config)}")
    
    def _create_dataloader(self, config: Dict[str, Any]) -> DataLoader:
        """
        从配置创建 DataLoader。
        
        Args:
            config: 数据加载器配置，包含：
                - dataset: 数据集实例或配置
                - batch_size, num_workers 等 DataLoader 参数
        """
        dataset = self._build_component(config.get('dataset'), "dataset")

        # 可选：限制用于一个 epoch 的样本数量，加速调试
        max_samples = config.get('max_samples')
        if isinstance(max_samples, int) and max_samples > 0:
            from torch.utils.data import Subset
            max_samples = min(max_samples, len(dataset))
            dataset = Subset(dataset, list(range(max_samples)))
        
        # 提取 DataLoader 参数
        loader_params = {
            'batch_size': config.get('batch_size', 16),
            'shuffle': config.get('shuffle', True),
            'num_workers': config.get('num_workers', 4),
            'pin_memory': config.get('pin_memory', True),
            'drop_last': config.get('drop_last', False),
        }
        # Windows 多进程下建议开启 persistent_workers，并可配置预取因子
        if loader_params['num_workers'] and loader_params['num_workers'] > 0:
            if 'persistent_workers' in config:
                loader_params['persistent_workers'] = config.get('persistent_workers')
            if 'prefetch_factor' in config:
                loader_params['prefetch_factor'] = config.get('prefetch_factor')
        
        # 如果提供了 collate_fn
        if 'collate_fn' in config:
            # collate_fn 通常是函数引用，不是类，所以单独处理
            loader_params['collate_fn'] = config['collate_fn']

        return DataLoader(dataset, **loader_params)
    
    def _build_lr_scheduler(self):
        """
        构建学习率调度器（可选）。
        """
        scheduler_config = self.config.get('scheduler')
        if scheduler_config:
            self.lr_scheduler = self._build_component(
                scheduler_config, 
                "scheduler", 
                optimizer=self.optimizer
            )
        else:
            self.lr_scheduler = None
    
    def _build_training_loop(self) -> TrainingLoop:
        """
        构建训练循环。
        
        根据配置选择合适的 TrainingLoop 实现。
        现在统一使用 StandardTrainingLoop，通过 use_amp 参数控制是否启用混合精度。
        
        Returns:
            TrainingLoop: 训练循环实例
        """
        # 从 trainer 配置中获取 use_amp 标志
        trainer_config = self.config.get('trainer', {})
        use_amp = trainer_config.get('use_amp', False)
        max_steps_per_epoch = trainer_config.get('max_steps_per_epoch')
        print_freq = trainer_config.get('print_freq', 50)
        # 梯度范数与裁剪相关配置（可选）
        clip_grad_norm = trainer_config.get('clip_grad_norm')
        clip_grad_until_step = trainer_config.get('clip_grad_until_step')
        log_grad_norm = trainer_config.get('log_grad_norm', False)
        grad_norm_type = trainer_config.get('grad_norm_type', 2.0)
        # 线性 warmup（按全局 step 计数）
        warmup_steps = trainer_config.get('warmup_steps', 0)
        warmup_factor = trainer_config.get('warmup_factor', 0.0)
        # 学习率调度步进维度：'epoch' 或 'step'
        scheduler_step_on = trainer_config.get('scheduler_step_on', 'epoch')

        # 准备训练循环所需的参数
        loop_params = {
            'model': self.model,
            'optimizer': self.optimizer,
            'loss_fn': self.loss_fn,
            'train_loader': self.train_loader,
            'device': self.device,
            'use_amp': use_amp,  # 传递 use_amp 参数
            'max_steps_per_epoch': max_steps_per_epoch,
            'print_freq': print_freq,
            'clip_grad_norm': clip_grad_norm,
            'clip_grad_until_step': clip_grad_until_step,
            'log_grad_norm': log_grad_norm,
            'grad_norm_type': grad_norm_type,
            'warmup_steps': warmup_steps,
            'warmup_factor': warmup_factor,
            'scheduler_step_on': scheduler_step_on,
        }
        
        # 添加可选参数
        if self.val_loader:
            loop_params['val_loader'] = self.val_loader
        if self.lr_scheduler:
            loop_params['lr_scheduler'] = self.lr_scheduler
        if self.loss_weight_scheduler:
            loop_params['loss_weight_scheduler'] = self.loss_weight_scheduler
        
        # 统一使用 StandardTrainingLoop
        return StandardTrainingLoop(**loop_params)
    
    def _build_callbacks(self) -> List[Callback]:
        """
        构建所有回调。
        
        内置回调：
        - Logger: 日志记录
        - CheckpointSaver: 保存检查点
        - ConfigSaver: 保存配置
        - Evaluator: 模型评估
        - EarlyStopping: 早停
        - ProgressBar: 进度条
        
        用户自定义回调也在这里添加。
        
        Returns:
            List[Callback]: 回调列表，已按优先级排序
        """
        callbacks = []
        
        # 从配置中获取回调列表
        callbacks_config = self.config.get('callbacks', [])
        
        for callback_config in callbacks_config:
            callback = self._build_component(callback_config, "callback")
            callbacks.append(callback)
        
        # 按优先级排序
        callbacks.sort()
        
        return callbacks
    
    def _build_callback_handler(self) -> CallbackHandler:
        """
        构建回调处理器。
        
        Returns:
            CallbackHandler: 回调处理器实例
        """
        return CallbackHandler(callbacks=self.callbacks)
    
    def _load_checkpoint_if_resume(self, state: TrainerState) -> TrainerState:
        """
        如果需要恢复训练，加载检查点。
        
        Args:
            state: 初始状态
            
        Returns:
            TrainerState: 从检查点恢复的状态
        """
        resume_path = self.config.get('resume')
        
        if not resume_path:
            return state
        
        # 使用新的 Trainer.load_checkpoint 方法
        # 注意：这里我们只返回更新后的 state，实际加载在 Trainer 实例化后完成
        # 为了简化，我们假设 resume 逻辑在 Trainer 外部或之后处理
        # 真正的恢复逻辑将在 Trainer 类中实现
        print(f"将在 Trainer 中从检查点恢复: {resume_path}")
        
        return state
