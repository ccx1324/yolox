import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset
from src.trainer.training_loop import StandardTrainingLoop
from src.models.yolo_head import YOLOBody
from src.evaluater.loss import YOLOXLoss
from src.trainer.state import TrainerState


@pytest.fixture
def components():
    """提供训练循环所需的基本组件。"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = YOLOBody(num_classes=5, phi='tiny').to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = YOLOXLoss(num_classes=5)
    
    # 创建一个假的数据加载器
    train_data = torch.randn(8, 3, 64, 64)
    # 目标: [batch, max_gt, 5] -> [cls, cx, cy, w, h]
    train_targets = torch.ones(8, 10, 5) * -1 # 填充-1
    train_targets[:, 0, 0] = 1 # 第一个GT是类别1
    train_targets[:, 0, 1:] = torch.tensor([32, 32, 10, 10])
    
    dataset = TensorDataset(train_data, train_targets)
    train_loader = DataLoader(dataset, batch_size=4)
    
    return {
        "model": model,
        "optimizer": optimizer,
        "loss_fn": loss_fn,
        "train_loader": train_loader,
        "device": device
    }

def test_standard_training_loop(components):
    """测试标准训练循环能否成功运行一个epoch。"""
    loop = StandardTrainingLoop(**components)
    state = TrainerState()
    
    epoch_metrics = loop.train_one_epoch(state)
    
    assert "loss" in epoch_metrics
    assert epoch_metrics["loss"] > 0
    assert state.global_step == len(components["train_loader"])

@pytest.mark.skipif(not torch.cuda.is_available(), reason="混合精度测试需要CUDA")
def test_mixed_precision_training_loop(components):
    """测试混合精度训练循环能否成功运行一个epoch。"""
    # 确保所有组件都在CUDA上
    if components["device"].type == 'cpu':
        pytest.skip("Skipping AMP test on CPU")

    components['use_amp'] = True
    loop = StandardTrainingLoop(**components)
    state = TrainerState()
    
    # 验证scaler被创建
    assert hasattr(loop, 'scaler')
    assert loop.scaler is not None
    
    epoch_metrics = loop.train_one_epoch(state)
    
    assert "loss" in epoch_metrics
    assert epoch_metrics["loss"] > 0
    assert state.global_step == len(components["train_loader"])

def test_loop_selection_in_builder(minimal_valid_config):
    """测试TrainerBuilder是否能根据配置正确选择训练循环。"""
    from src.trainer.builder import TrainerBuilder

    # 1. 测试标准循环 (默认)
    config_std = minimal_valid_config.copy()
    if 'trainer' in config_std and 'use_amp' in config_std['trainer']:
        del config_std['trainer']['use_amp']
        
    builder_std = TrainerBuilder(config_std)
    trainer_std = builder_std.build()
    assert isinstance(trainer_std.training_loop, StandardTrainingLoop)
    assert not trainer_std.training_loop.use_amp

    # 2. 测试混合精度循环
    if torch.cuda.is_available():
        config_amp = minimal_valid_config.copy()
        if 'trainer' not in config_amp:
            config_amp['trainer'] = {}
        config_amp['trainer']['use_amp'] = True
        # 在 minimal_valid_config 中 device 已经是 cuda
        
        builder_amp = TrainerBuilder(config_amp)
        trainer_amp = builder_amp.build()
        assert isinstance(trainer_amp.training_loop, StandardTrainingLoop)
        assert trainer_amp.training_loop.use_amp

    # 3. 在CPU上请求AMP应失败
    config_amp_cpu = minimal_valid_config.copy()
    if 'trainer' not in config_amp_cpu:
        config_amp_cpu['trainer'] = {}
    config_amp_cpu['trainer']['use_amp'] = True
    config_amp_cpu['trainer']['device'] = 'cpu' # 强制 device
    
    builder_amp_cpu = TrainerBuilder(config_amp_cpu)
    # 异常现在在 TrainingLoop 的构造函数中抛出，并被 builder 包装
    with pytest.raises(RuntimeError, match="构建 Trainer 失败: 混合精度训练需要 CUDA 设备"):
        builder_amp_cpu.build()
