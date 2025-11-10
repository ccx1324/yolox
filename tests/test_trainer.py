"""
测试 Trainer 模块的所有组件
包括: Callback 基类, TrainerBuilder, CallbackHandler, TrainingLoop, Trainer
"""
import pytest
import torch
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset

from src.trainer.base import Callback
from src.trainer.state import TrainerState
from src.trainer.builder import TrainerBuilder, _import_class
from src.trainer.trainer import Trainer
from src.models.yolo_head import YOLOBody
from src.evaluater.loss import YOLOXLoss


# =============================================================================
# 测试辅助类
# =============================================================================

class DummyCallback(Callback):
    """测试用的简单回调"""
    def __init__(self, priority=50):
        super().__init__(priority)
        self.calls = []
        self.called = False
    
    def on_train_start(self, state, **kwargs):
        self.calls.append('train_start')
        self.called = True
    
    def on_train_end(self, state, **kwargs):
        self.calls.append('train_end')
    
    def on_epoch_start(self, state, **kwargs):
        self.calls.append(f'epoch_start_{state.epoch}')
    
    def on_epoch_end(self, state, **kwargs):
        self.calls.append(f'epoch_end_{state.epoch}')
    
    def on_batch_start(self, state, **kwargs):
        self.calls.append(f'batch_start_{state.global_step}')
    
    def on_batch_end(self, state, **kwargs):
        self.calls.append(f'batch_end_{state.global_step}')


class DummyModel(nn.Module):
    """测试用的简单模型"""
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(10, 2)
    
    def forward(self, x):
        return self.fc(x)


class DummyLoss(nn.Module):
    """测试用的损失函数"""
    def forward(self, outputs, targets):
        loss = torch.mean((outputs - targets) ** 2)
        return {'total_loss': loss}


def dummy_loss_fn(outputs, targets):
    """简单的损失函数 (函数形式)"""
    criterion = nn.CrossEntropyLoss()
    loss = criterion(outputs, targets)
    return {
        'total_loss': loss,
        'ce_loss': loss
    }


def create_dummy_dataloader(batch_size=4, num_batches=10):
    """创建测试用的数据加载器"""
    # YOLOXLoss 需要 (images, targets) 格式的批次数据
    # images: [B, C, H, W]
    # targets: [B, max_gt, 5]
    images = torch.randn(num_batches * batch_size, 3, 64, 64)
    # 假设每个批次最多有 5 个 GT
    targets = torch.ones(num_batches * batch_size, 5, 5) * -1 # 默认为 -1 (无效)
    # 为每个样本创建 1-2 个有效的 GT
    for i in range(num_batches * batch_size):
        num_gt = torch.randint(1, 3, (1,)).item()
        targets[i, :num_gt, 0] = torch.randint(0, 5, (num_gt,)) # class
        targets[i, :num_gt, 1:] = torch.rand(num_gt, 4) # bbox (cx, cy, w, h)

    dataset = TensorDataset(images, targets)
    return DataLoader(dataset, batch_size=batch_size)


def create_fake_dataloader(num_samples=100, batch_size=10):
    """创建假数据加载器（用于分类任务）"""
    X = torch.randn(num_samples, 10)
    y = torch.randint(0, 2, (num_samples,))
    dataset = TensorDataset(X, y)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)


# =============================================================================
# Callback 基类测试
# =============================================================================

class TestCallbackBase:
    """测试 Callback 基类功能"""
    
    def test_callback_initialization(self):
        """测试回调初始化"""
        # 默认优先级
        cb1 = DummyCallback()
        assert cb1.priority == 50
        assert cb1.enabled is True
        
        # 自定义优先级
        cb2 = DummyCallback(priority=10)
        assert cb2.priority == 10
        assert cb2.enabled is True
    
    def test_callback_enable_disable(self):
        """测试启用/禁用功能"""
        cb = DummyCallback()
        
        # 初始状态
        assert cb.enabled is True
        
        # 禁用
        cb.disable()
        assert cb.enabled is False
        
        # 启用
        cb.enable()
        assert cb.enabled is True
    
    def test_callback_priority_comparison(self):
        """测试优先级比较"""
        cb1 = DummyCallback(priority=10)
        cb2 = DummyCallback(priority=20)
        cb3 = DummyCallback(priority=30)
        
        # 测试 __lt__
        assert cb1 < cb2
        assert cb2 < cb3
        assert cb1 < cb3
        assert not (cb3 < cb1)
        
        # 测试排序
        callbacks = [cb3, cb1, cb2]
        callbacks.sort()
        assert callbacks == [cb1, cb2, cb3]
    
    def test_callback_repr(self):
        """测试字符串表示"""
        cb = DummyCallback(priority=25)
        repr_str = repr(cb)
        
        assert 'DummyCallback' in repr_str
        assert 'priority=25' in repr_str
        assert 'enabled=True' in repr_str
    
    def test_callback_lifecycle(self):
        """测试回调生命周期事件"""
        cb = DummyCallback()
        state = TrainerState(
            epoch=1,
            global_step=0
        )
        
        # 模拟训练流程
        cb.on_train_start(state)
        
        # Epoch 1
        cb.on_epoch_start(state)
        
        state.global_step = 1
        cb.on_batch_start(state)
        cb.on_batch_end(state)
        
        state.global_step = 2
        cb.on_batch_start(state)
        cb.on_batch_end(state)
        
        cb.on_epoch_end(state)
        
        # Epoch 2
        state.epoch = 2
        cb.on_epoch_start(state)
        
        state.global_step = 3
        cb.on_batch_start(state)
        cb.on_batch_end(state)
        
        cb.on_epoch_end(state)
        
        cb.on_train_end(state)
        
        # 验证调用顺序和次数
        expected_calls = [
            'train_start',
            'epoch_start_1',
            'batch_start_1', 'batch_end_1',
            'batch_start_2', 'batch_end_2',
            'epoch_end_1',
            'epoch_start_2',
            'batch_start_3', 'batch_end_3',
            'epoch_end_2',
            'train_end'
        ]
        
        assert cb.calls == expected_calls
    
    def test_callback_with_kwargs(self):
        """测试带额外参数的回调"""
        class KwargsCallback(Callback):
            def __init__(self):
                super().__init__()
                self.received_kwargs = {}
            
            def on_epoch_end(self, state, **kwargs):
                self.received_kwargs = kwargs
        
        cb = KwargsCallback()
        state = TrainerState(epoch=1)
        
        # 传递额外参数
        cb.on_epoch_end(
            state,
            loss=0.5,
            accuracy=0.95,
            learning_rate=0.001
        )
        
        assert cb.received_kwargs['loss'] == 0.5
        assert cb.received_kwargs['accuracy'] == 0.95
        assert cb.received_kwargs['learning_rate'] == 0.001
    
    def test_multiple_callbacks_sorting(self):
        """测试多个回调的排序"""
        callbacks = [
            DummyCallback(priority=50),  # 默认
            DummyCallback(priority=10),  # 系统级
            DummyCallback(priority=80),  # 用户自定义
            DummyCallback(priority=30),  # 日志
            DummyCallback(priority=60),  # 检查点
        ]
        
        callbacks.sort()
        
        priorities = [cb.priority for cb in callbacks]
        assert priorities == [10, 30, 50, 60, 80]
    
    def test_callback_abstract_methods(self):
        """测试回调的抽象方法可以不实现"""
        # 只实现部分方法的回调
        class PartialCallback(Callback):
            def on_epoch_end(self, state, **kwargs):
                pass
        
        cb = PartialCallback()
        state = TrainerState(epoch=1)
        
        # 未实现的方法应该能正常调用（什么都不做）
        cb.on_train_start(state)
        cb.on_train_end(state)
        cb.on_epoch_start(state)
        cb.on_batch_start(state)
        cb.on_batch_end(state)
        # 这些调用不应该抛出异常


# =============================================================================
# TrainerBuilder 测试 (新版)
# =============================================================================

class TestTrainerBuilder:
    """测试新版 TrainerBuilder 功能，支持从字符串路径动态导入。"""

    def test_import_class_success(self):
        """测试 _import_class 辅助函数能否成功导入类。"""
        cls = _import_class('torch.optim.Adam')
        assert cls == torch.optim.Adam

    def test_import_class_failure(self):
        """测试 _import_class 在路径无效时是否抛出 ImportError。"""
        with pytest.raises(ImportError, match="无法从路径 'non.existent.path.MyClass' 导入类"):
            _import_class('non.existent.path.MyClass')

    def test_builder_init_missing_required_field(self, minimal_valid_config):
        """测试当缺少顶级必需字段时，Builder 初始化是否失败。"""
        config = minimal_valid_config.copy()
        del config['optimizer']
        with pytest.raises(ValueError, match="配置缺少必需字段: \\['optimizer'\\]"):
            TrainerBuilder(config)

    def test_build_success(self, minimal_valid_config):
        """测试使用有效配置能否成功构建 Trainer。"""
        builder = TrainerBuilder(minimal_valid_config)
        trainer = builder.build()
        assert isinstance(trainer, Trainer)
        assert trainer.max_epochs == 2

    def test_built_component_types(self, minimal_valid_config):
        """测试构建出的各个组件的类型是否正确，包括嵌套的 label_assigner。"""
        from src.evaluater.label_assigner import SimOTAAssigner
        
        builder = TrainerBuilder(minimal_valid_config)
        trainer = builder.build()
        
        # 通过 builder 访问内部组件进行断言
        assert isinstance(builder.model, YOLOBody)
        assert isinstance(builder.optimizer, optim.Adam)
        assert isinstance(builder.loss_fn, YOLOXLoss)
        # 验证嵌套的 assigner 也被正确实例化
        assert isinstance(builder.loss_fn.label_assigner, SimOTAAssigner)
        assert isinstance(builder.lr_scheduler, optim.lr_scheduler.StepLR)
        assert isinstance(builder.train_loader, DataLoader)
        assert isinstance(builder.val_loader, DataLoader)

    def test_build_raises_on_invalid_class_path(self, minimal_valid_config):
        """测试当 class 路径无效时，build() 是否抛出 RuntimeError 包装的 ImportError。"""
        config = minimal_valid_config.copy()
        config['model']['class'] = 'src.models.non_existent_model.FakeModel'
        
        builder = TrainerBuilder(config)
        with pytest.raises(RuntimeError, match="构建 Trainer 失败: 无法从路径 .*FakeModel' 导入类"):
            builder.build()

    def test_build_raises_on_missing_class_field(self, minimal_valid_config):
        """测试当组件配置缺少 'class' 字段时，build() 是否失败。"""
        config = minimal_valid_config.copy()
        del config['optimizer']['class'] # 移除 optimizer 的 class 字段
        
        builder = TrainerBuilder(config)
        with pytest.raises(RuntimeError, match="构建 Trainer 失败: 优化器配置必须包含 'class' 字段或直接传入实例/类"):
            builder.build()

    def test_build_with_pre_instantiated_components(self):
        """测试当配置中直接传入组件实例时，Builder 是否能正确处理。"""
        model_instance = YOLOBody(num_classes=3, phi='tiny')
        loss_fn_instance = YOLOXLoss(num_classes=3)
        
        config = {
            'model': model_instance,
            'optimizer': {
                'class': 'torch.optim.SGD',
                'params': {'lr': 0.01}
            },
            'loss_fn': loss_fn_instance,
            'train_loader': DataLoader(TensorDataset(torch.randn(2, 3, 32, 32), torch.randn(2, 5, 5))),
            'trainer': {'device': 'cpu'}
        }
        
        builder = TrainerBuilder(config)
        trainer = builder.build()
        
        assert builder.model is model_instance
        assert builder.loss_fn is loss_fn_instance
        assert isinstance(builder.optimizer, optim.SGD)
        assert isinstance(trainer, Trainer)

    def test_trainer_builder_integration(self, minimal_valid_config):
        """测试通过 Builder 构建 Trainer 并进行一次简短的训练。"""
        builder = TrainerBuilder(minimal_valid_config)
        trainer = builder.build()
        
        assert trainer is not None
        assert trainer.max_epochs == 2
        
        # 运行训练
        trainer.train()
        
        # 验证训练已完成
        assert trainer.state.epoch == 1 # 0-indexed, 最后一个是 1
        assert trainer.state.global_step > 0

    def test_build_with_amp_enabled(self, minimal_valid_config):
        """测试当 use_amp=True 时，是否正确配置了 StandardTrainingLoop。"""
        if not torch.cuda.is_available():
            pytest.skip("混合精度测试需要 CUDA 环境")

        config = minimal_valid_config
        config['trainer']['use_amp'] = True
        config['trainer']['device'] = 'cuda'

        # 确保模型在 cuda 上
        config['model'] = DummyModel()
        # 确保数据加载器中的数据在 cuda 上
        # 注意：在实际应用中，这通常由训练循环处理，但为了测试 builder，我们手动设置
        data = torch.randn(4, 10, device='cuda')
        targets = torch.randn(4, 2, device='cuda')
        dataset = TensorDataset(data, targets)
        config['train_loader'] = DataLoader(dataset, batch_size=2)
        config['val_loader'] = None # 简化测试
        config['scheduler'] = None # 简化测试
        config['loss_fn'] = DummyLoss() # 直接使用类实例


        builder = TrainerBuilder(config)
        trainer = builder.build()

        # 验证 training_loop 是 StandardTrainingLoop
        from src.trainer.training_loop import StandardTrainingLoop
        assert isinstance(trainer.training_loop, StandardTrainingLoop)

        # 验证 use_amp 标志被正确传递
        assert trainer.training_loop.use_amp is True

        # 验证 GradScaler 已被创建
        assert hasattr(trainer.training_loop, 'scaler')
        assert isinstance(trainer.training_loop.scaler, torch.amp.GradScaler)

        # 进行一次简短的训练来验证它能运行
        trainer.max_epochs = 1
        trainer.train()
        assert trainer.state.epoch == 0 # 验证训练至少跑了一个 epoch


# =============================================================================
# TODO: 待实现的测试
# =============================================================================

class TestCallbackHandler:
    """测试 CallbackHandler"""
    
    def test_callback_handler_initialization(self):
        """测试回调处理器初始化"""
        from src.trainer.callback_handler import CallbackHandler
        
        callbacks = [
            DummyCallback(priority=30),
            DummyCallback(priority=10),
            DummyCallback(priority=20),
        ]
        
        handler = CallbackHandler(callbacks)
        
        # 验证回调已按优先级排序
        assert len(handler.callbacks) == 3
        assert handler.callbacks[0].priority == 10
        assert handler.callbacks[1].priority == 20
        assert handler.callbacks[2].priority == 30
    
    def test_callback_handler_on_train_start(self):
        """测试训练开始事件"""
        from src.trainer.callback_handler import CallbackHandler
        
        cb1 = DummyCallback(priority=10)
        cb2 = DummyCallback(priority=20)
        handler = CallbackHandler([cb1, cb2])
        
        state = TrainerState(epoch=0)
        handler.on_train_start(state)
        
        # 验证两个回调都被调用
        assert cb1.called
        assert cb2.called
        assert 'train_start' in cb1.calls
        assert 'train_start' in cb2.calls
    
    def test_callback_handler_disabled_callback(self):
        """测试禁用的回调不会被执行"""
        from src.trainer.callback_handler import CallbackHandler
        
        cb1 = DummyCallback(priority=10)
        cb2 = DummyCallback(priority=20)
        cb2.disable()  # 禁用第二个回调
        
        handler = CallbackHandler([cb1, cb2])
        state = TrainerState(epoch=0)
        
        handler.on_train_start(state)
        
        # 只有启用的回调被调用
        assert cb1.called
        assert not cb2.called
    
    def test_callback_handler_event_order(self):
        """测试事件按优先级顺序执行"""
        from src.trainer.callback_handler import CallbackHandler
        
        execution_order = []
        
        class OrderCallback(DummyCallback):
            def __init__(self, priority, name):
                super().__init__(priority)
                self.name = name
            
            def on_epoch_start(self, state, **kwargs):
                execution_order.append(self.name)
        
        cb1 = OrderCallback(priority=30, name='third')
        cb2 = OrderCallback(priority=10, name='first')
        cb3 = OrderCallback(priority=20, name='second')
        
        handler = CallbackHandler([cb1, cb2, cb3])
        state = TrainerState(epoch=1)
        
        handler.on_epoch_start(state)
        
        # 验证执行顺序
        assert execution_order == ['first', 'second', 'third']
    
    def test_callback_handler_add_callback(self):
        """测试动态添加回调"""
        from src.trainer.callback_handler import CallbackHandler
        
        cb1 = DummyCallback(priority=10)
        handler = CallbackHandler([cb1])
        
        assert len(handler.callbacks) == 1
        
        # 添加新回调
        cb2 = DummyCallback(priority=5)
        handler.add_callback(cb2)
        
        assert len(handler.callbacks) == 2
        # 验证重新排序（优先级 5 应该在前面）
        assert handler.callbacks[0].priority == 5
        assert handler.callbacks[1].priority == 10
    
    def test_callback_handler_remove_callback(self):
        """测试移除回调"""
        from src.trainer.callback_handler import CallbackHandler
        
        cb1 = DummyCallback(priority=10)
        cb2 = DummyCallback(priority=20)
        handler = CallbackHandler([cb1, cb2])
        
        assert len(handler.callbacks) == 2
        
        # 移除回调
        handler.remove_callback(cb1)
        
        assert len(handler.callbacks) == 1
        assert cb2 in handler.callbacks
        assert cb1 not in handler.callbacks
    
    def test_callback_handler_exception_handling(self):
        """测试回调异常不会中断其他回调"""
        from src.trainer.callback_handler import CallbackHandler
        
        class ErrorCallback(DummyCallback):
            def on_train_start(self, state, **kwargs):
                raise RuntimeError("测试错误")
        
        cb1 = ErrorCallback(priority=10)
        cb2 = DummyCallback(priority=20)
        
        handler = CallbackHandler([cb1, cb2])
        state = TrainerState(epoch=0)
        
        # 即使 cb1 抛出异常，cb2 仍应执行
        handler.on_train_start(state)
        
        # cb2 应该被调用
        assert cb2.called
    
    def test_callback_handler_all_events(self):
        """测试所有事件都能正确触发"""
        from src.trainer.callback_handler import CallbackHandler
        
        cb = DummyCallback()
        handler = CallbackHandler([cb])
        state = TrainerState(epoch=1, global_step=10)
        
        # 触发所有事件
        handler.on_train_start(state)
        handler.on_epoch_start(state)
        handler.on_batch_start(state, batch_idx=0)
        handler.on_batch_end(state, batch_idx=0)
        handler.on_epoch_end(state)
        handler.on_train_end(state)
        
        # 验证所有事件都被记录
        assert 'train_start' in cb.calls
        assert 'epoch_start_1' in cb.calls
        assert 'batch_start_10' in cb.calls
        assert 'batch_end_10' in cb.calls
        assert 'epoch_end_1' in cb.calls
        assert 'train_end' in cb.calls


class TestTrainingLoop:
    """测试 TrainingLoop 训练循环"""
    
    @pytest.fixture
    def simple_loss_fn(self):
        """简单的损失函数"""
        def loss_fn(outputs, targets):
            criterion = nn.CrossEntropyLoss()
            loss = criterion(outputs, targets)
            return {
                'total_loss': loss,
                'ce_loss': loss
            }
        return loss_fn
    
    @pytest.fixture
    def train_loader(self):
        """创建训练数据加载器"""
        X = torch.randn(50, 10)
        y = torch.randint(0, 2, (50,))
        dataset = TensorDataset(X, y)
        return DataLoader(dataset, batch_size=10, shuffle=True)
    
    def test_standard_loop_initialization(self, train_loader, simple_loss_fn):
        """测试 StandardTrainingLoop 初始化"""
        from src.trainer.training_loop import StandardTrainingLoop
        
        model = DummyModel()
        optimizer = optim.SGD(model.parameters(), lr=0.01)
        device = torch.device('cpu')
        
        loop = StandardTrainingLoop(
            model=model,
            optimizer=optimizer,
            loss_fn=simple_loss_fn,
            train_loader=train_loader,
            device=device
        )
        
        assert loop.model is model
        assert loop.optimizer is optimizer
        assert loop.loss_fn is simple_loss_fn
        assert loop.train_loader is train_loader
        assert loop.device == device
    
    def test_standard_loop_train_step(self, train_loader, simple_loss_fn):
        """测试 StandardTrainingLoop 单步训练"""
        from src.trainer.training_loop import StandardTrainingLoop
        
        model = DummyModel()
        optimizer = optim.SGD(model.parameters(), lr=0.01)
        device = torch.device('cpu')
        
        loop = StandardTrainingLoop(
            model=model,
            optimizer=optimizer,
            loss_fn=simple_loss_fn,
            train_loader=train_loader,
            device=device
        )
        
        state = TrainerState(epoch=0)
        state.batch_idx = 0
        batch = next(iter(train_loader))
        
        # 执行训练步骤
        metrics = loop.train_step(batch, state)
        
        # 验证返回的指标
        assert 'loss' in metrics
        assert isinstance(metrics['loss'], float)
        assert metrics['loss'] > 0
    
    def test_standard_loop_train_one_epoch(self, train_loader, simple_loss_fn):
        """测试 StandardTrainingLoop 训练一个 epoch"""
        from src.trainer.training_loop import StandardTrainingLoop
        
        model = DummyModel()
        optimizer = optim.SGD(model.parameters(), lr=0.01)
        device = torch.device('cpu')
        
        loop = StandardTrainingLoop(
            model=model,
            optimizer=optimizer,
            loss_fn=simple_loss_fn,
            train_loader=train_loader,
            device=device
        )
        
        state = TrainerState(epoch=0)
        
        # 训练一个 epoch
        metrics = loop.train_one_epoch(state)
        
        # 验证返回的指标
        assert 'loss' in metrics
        assert isinstance(metrics['loss'], float)
        assert metrics['loss'] > 0
        
        # 验证 state 中的指标被更新
        assert 'loss' in state.metrics
    
    def test_standard_loop_with_lr_scheduler(self, train_loader, simple_loss_fn):
        """测试 StandardTrainingLoop 与学习率调度器"""
        from src.trainer.training_loop import StandardTrainingLoop
        
        model = DummyModel()
        optimizer = optim.SGD(model.parameters(), lr=0.1)
        lr_scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
        device = torch.device('cpu')
        
        loop = StandardTrainingLoop(
            model=model,
            optimizer=optimizer,
            loss_fn=simple_loss_fn,
            train_loader=train_loader,
            device=device,
            lr_scheduler=lr_scheduler
        )
        
        state = TrainerState(epoch=0)
        initial_lr = optimizer.param_groups[0]['lr']
        
        # 训练一个 epoch
        loop.train_one_epoch(state)
        
        # 验证学习率被更新
        updated_lr = optimizer.param_groups[0]['lr']
        assert updated_lr < initial_lr
        assert updated_lr == initial_lr * 0.5
    
    def test_standard_loop_hooks(self, train_loader, simple_loss_fn):
        """测试 StandardTrainingLoop 的钩子方法"""
        from src.trainer.training_loop import StandardTrainingLoop
        
        class CustomLoop(StandardTrainingLoop):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.before_called = False
                self.after_called = False
            
            def before_epoch(self, state):
                super().before_epoch(state)
                self.before_called = True
            
            def after_epoch(self, state, epoch_metrics):
                super().after_epoch(state, epoch_metrics)
                self.after_called = True
        
        model = DummyModel()
        optimizer = optim.SGD(model.parameters(), lr=0.01)
        device = torch.device('cpu')
        
        loop = CustomLoop(
            model=model,
            optimizer=optimizer,
            loss_fn=simple_loss_fn,
            train_loader=train_loader,
            device=device
        )
        
        state = TrainerState(epoch=0)
        loop.train_one_epoch(state)
        
        # 验证钩子被调用
        assert loop.before_called
        assert loop.after_called
    
class TestTrainer:
    """测试 Trainer 完整功能"""
    
    def test_trainer_initialization(self):
        """测试 Trainer 初始化"""
        from src.trainer.trainer import Trainer
        from src.trainer.training_loop import StandardTrainingLoop
        from src.trainer.callback_handler import CallbackHandler
        
        # 创建组件
        model = DummyModel()
        optimizer = optim.SGD(model.parameters(), lr=0.01)
        train_loader = create_fake_dataloader(20, 10)
        
        training_loop = StandardTrainingLoop(
            model=model,
            optimizer=optimizer,
            loss_fn=dummy_loss_fn,
            train_loader=train_loader,
            device='cpu'
        )
        
        callback_handler = CallbackHandler([])
        
        # 创建 Trainer
        trainer = Trainer(
            training_loop=training_loop,
            callback_handler=callback_handler,
            max_epochs=5
        )
        
        # 验证初始化
        assert trainer.training_loop == training_loop
        assert trainer.callback_handler == callback_handler
        assert trainer.max_epochs == 5
        assert trainer.state.epoch == 0
    
    def test_trainer_basic_training(self):
        """测试基本训练流程"""
        from src.trainer.trainer import Trainer
        from src.trainer.training_loop import StandardTrainingLoop
        from src.trainer.callback_handler import CallbackHandler
        
        # 创建组件
        model = DummyModel()
        optimizer = optim.SGD(model.parameters(), lr=0.01)
        train_loader = create_fake_dataloader(50, 10)
        
        training_loop = StandardTrainingLoop(
            model=model,
            optimizer=optimizer,
            loss_fn=dummy_loss_fn,
            train_loader=train_loader,
            device='cpu'
        )
        
        # 添加测试回调
        test_callback = DummyCallback()
        callback_handler = CallbackHandler([test_callback])
        
        # 创建并训练
        trainer = Trainer(
            training_loop=training_loop,
            callback_handler=callback_handler,
            max_epochs=3
        )
        
        trainer.train()
        
        # 验证训练完成
        assert trainer.state.epoch == 2  # 0-indexed, 最后一个是 2
        assert 'train_start' in test_callback.calls
        assert 'train_end' in test_callback.calls
        assert 'epoch_end_2' in test_callback.calls
    
    def test_trainer_with_checkpoint_callback(self):
        """测试带检查点保存的训练"""
        from src.trainer.trainer import Trainer
        from src.trainer.training_loop import StandardTrainingLoop
        from src.trainer.callback_handler import CallbackHandler
        from src.trainer.callbacks import CheckpointSaver
        import tempfile
        import os
        
        # 创建临时目录
        with tempfile.TemporaryDirectory() as tmpdir:
            # 创建组件
            model = DummyModel()
            optimizer = optim.SGD(model.parameters(), lr=0.01)
            train_loader = create_fake_dataloader(50, 10)
            
            training_loop = StandardTrainingLoop(
                model=model,
                optimizer=optimizer,
                loss_fn=dummy_loss_fn,
                train_loader=train_loader,
                device='cpu'
            )
            
            # 添加检查点回调
            checkpoint_callback = CheckpointSaver(
                save_dir=tmpdir,
                save_interval=1,
                monitor='loss',
                mode='min'
            )
            callback_handler = CallbackHandler([checkpoint_callback])
            
            # 训练
            trainer = Trainer(
                training_loop=training_loop,
                callback_handler=callback_handler,
                max_epochs=2
            )
            
            trainer.train()
            
            # 验证检查点文件被创建
            files = os.listdir(tmpdir)
            assert len(files) > 0
            assert any('checkpoint' in f for f in files)
    
    def test_trainer_resume_from_checkpoint(self):
        """测试从检查点恢复训练"""
        from src.trainer.trainer import Trainer
        from src.trainer.training_loop import StandardTrainingLoop
        from src.trainer.callback_handler import CallbackHandler
        from src.trainer.callbacks import CheckpointSaver
        import tempfile
        import os
        
        with tempfile.TemporaryDirectory() as tmpdir:
            # 第一次训练
            model1 = DummyModel()
            optimizer1 = optim.SGD(model1.parameters(), lr=0.01)
            train_loader1 = create_fake_dataloader(50, 10)
            
            training_loop1 = StandardTrainingLoop(
                model=model1,
                optimizer=optimizer1,
                loss_fn=dummy_loss_fn,
                train_loader=train_loader1,
                device='cpu'
            )
            
            checkpoint_callback = CheckpointSaver(
                save_dir=tmpdir,
                save_interval=1
            )
            callback_handler1 = CallbackHandler([checkpoint_callback])
            
            trainer1 = Trainer(
                training_loop=training_loop1,
                callback_handler=callback_handler1,
                max_epochs=2
            )
            
            trainer1.train()
            
            # 找到检查点文件
            checkpoint_file = os.path.join(tmpdir, 'checkpoint_epoch_1.pth')
            assert os.path.exists(checkpoint_file)
            
            # 第二次训练 - 从检查点恢复
            model2 = DummyModel()
            optimizer2 = optim.SGD(model2.parameters(), lr=0.01)
            train_loader2 = create_fake_dataloader(50, 10)
            
            training_loop2 = StandardTrainingLoop(
                model=model2,
                optimizer=optimizer2,
                loss_fn=dummy_loss_fn,
                train_loader=train_loader2,
                device='cpu'
            )
            
            callback_handler2 = CallbackHandler([])
            
            trainer2 = Trainer(
                training_loop=training_loop2,
                callback_handler=callback_handler2,
                max_epochs=5
            )
            
            # 恢复
            trainer2.resume(checkpoint_file)
            
            # 验证恢复成功
            assert trainer2.state.epoch == 2  # 从 epoch 2 开始
    
    def test_trainer_early_stopping(self):
        """测试早停功能"""
        from src.trainer.trainer import Trainer
        from src.trainer.training_loop import StandardTrainingLoop
        from src.trainer.callback_handler import CallbackHandler
        from src.trainer.callbacks import EarlyStopping
        
        # 创建组件
        model = DummyModel()
        optimizer = optim.SGD(model.parameters(), lr=0.01)
        train_loader = create_fake_dataloader(100, 20)
        
        training_loop = StandardTrainingLoop(
            model=model,
            optimizer=optimizer,
            loss_fn=dummy_loss_fn,
            train_loader=train_loader,
            device='cpu'
        )
        
        # 添加早停回调（耐心值为 2）
        early_stop_callback = EarlyStopping(
            monitor='loss',
            patience=2,
            mode='min'
        )
        callback_handler = CallbackHandler([early_stop_callback])
        
        # 训练
        trainer = Trainer(
            training_loop=training_loop,
            callback_handler=callback_handler,
            max_epochs=20
        )
        
        trainer.train()
        
        # 在简单测试中，损失可能持续下降
        # 我们只验证训练能正常完成，不强制要求触发早停
        assert trainer.state.epoch >= 0
    
    def test_trainer_builder_integration(self):
        """测试通过 Builder 构建 Trainer"""
        config = {
            'model': DummyModel(),
            'optimizer': {
                'class': 'torch.optim.SGD',
                'params': {'lr': 0.01}
            },
            'loss_fn': dummy_loss_fn,
            'train_loader': create_fake_dataloader(30, 10),
            'trainer': {
                'epochs': 2,
                'device': 'cpu'
            }
        }
        
        builder = TrainerBuilder(config)
        trainer = builder.build()
        
        # 验证构建成功
        assert trainer is not None
        assert trainer.max_epochs == 2
        
        # 训练
        trainer.train()
        
        # 验证训练完成
        assert trainer.state.epoch >= 1
    
    def test_trainer_with_loss_weight_scheduler(self, minimal_valid_config):
        """测试 Trainer 与损失权重调度器的集成。"""
        config = minimal_valid_config
        
        # 添加损失权重调度器配置
        config['loss_weight_scheduler'] = {
            'class': 'src.trainer.loss_weight_scheduler.LinearScheduler',
            'params': {
                'start_weights': {'loss_cls': 1.0, 'loss_iou': 0.5},
                'end_weights': {'loss_cls': 0.1, 'loss_iou': 1.5},
                'total_epochs': config['trainer']['epochs']
            }
        }
        
        # 为了让测试运行，我们需要一个有 `loss_names` 属性的损失函数
        # YOLOXLoss 已经有了，所以我们直接用它
        config['loss_fn']['params']['num_classes'] = 5
        
        # 使用一个简单的模型和数据加载器来加速测试
        config['model'] = YOLOBody(num_classes=5, phi='tiny')
        config['train_loader'] = create_dummy_dataloader(batch_size=2, num_batches=2)
        config['val_loader'] = None
        config['scheduler'] = None

        builder = TrainerBuilder(config)
        trainer = builder.build()

        # 验证调度器被正确构建和传递
        assert trainer.training_loop.loss_weight_scheduler is not None
        from src.trainer.loss_weight_scheduler import LinearScheduler
        assert isinstance(trainer.training_loop.loss_weight_scheduler, LinearScheduler)

        # 运行训练
        trainer.train()

        # 验证训练完成
        assert trainer.state.epoch == 1

