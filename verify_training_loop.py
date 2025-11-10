"""
快速验证 TrainingLoop 实现
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from src.trainer.training_loop import StandardTrainingLoop, MixedPrecisionTrainingLoop
from src.trainer.state import TrainerState


# 创建简单的模型和数据
class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(10, 2)
    
    def forward(self, x):
        return self.fc(x)


def simple_loss_fn(outputs, targets):
    """简单的损失函数"""
    criterion = nn.CrossEntropyLoss()
    loss = criterion(outputs, targets)
    return {
        'total_loss': loss,
        'ce_loss': loss
    }


# 创建假数据
def create_fake_data(num_samples=100, batch_size=10):
    """创建假数据用于测试"""
    X = torch.randn(num_samples, 10)
    y = torch.randint(0, 2, (num_samples,))
    dataset = TensorDataset(X, y)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    return loader


print("=" * 60)
print("测试 TrainingLoop 实现")
print("=" * 60)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\n使用设备: {device}")

# 测试 1: StandardTrainingLoop
print("\n[测试 1] StandardTrainingLoop - 基本训练")
print("-" * 60)

model = SimpleModel().to(device)
optimizer = optim.SGD(model.parameters(), lr=0.01)
train_loader = create_fake_data(num_samples=50, batch_size=10)

loop = StandardTrainingLoop(
    model=model,
    optimizer=optimizer,
    loss_fn=simple_loss_fn,
    train_loader=train_loader,
    device=device
)

state = TrainerState(epoch=0)
print("开始训练一个 epoch...")
metrics = loop.train_one_epoch(state)

print(f"训练完成！")
print(f"  - 平均损失: {metrics['loss']:.4f}")
print(f"  - CE 损失: {metrics.get('ce_loss', 0):.4f}")
print(f"  - Batch 数量: {len(train_loader)}")
assert 'loss' in metrics
assert metrics['loss'] > 0
print("✅ 测试 1 通过: StandardTrainingLoop 正常工作")


# 测试 2: train_step 单独测试
print("\n[测试 2] StandardTrainingLoop - 单步训练")
print("-" * 60)

model2 = SimpleModel().to(device)
optimizer2 = optim.SGD(model2.parameters(), lr=0.01)
train_loader2 = create_fake_data(num_samples=10, batch_size=10)

loop2 = StandardTrainingLoop(
    model=model2,
    optimizer=optimizer2,
    loss_fn=simple_loss_fn,
    train_loader=train_loader2,
    device=device
)

state2 = TrainerState(epoch=0)
state2.batch_idx = 0  # 直接设置属性
batch = next(iter(train_loader2))
print("执行单个训练步骤...")
step_metrics = loop2.train_step(batch, state2)

print(f"步骤完成！")
print(f"  - 损失: {step_metrics['loss']:.4f}")
assert 'loss' in step_metrics
assert step_metrics['loss'] > 0
print("✅ 测试 2 通过: train_step 正常工作")


# 测试 3: 学习率调度器
print("\n[测试 3] StandardTrainingLoop - 学习率调度")
print("-" * 60)

model3 = SimpleModel().to(device)
optimizer3 = optim.SGD(model3.parameters(), lr=0.1)
lr_scheduler = optim.lr_scheduler.StepLR(optimizer3, step_size=1, gamma=0.5)
train_loader3 = create_fake_data(num_samples=50, batch_size=10)

loop3 = StandardTrainingLoop(
    model=model3,
    optimizer=optimizer3,
    loss_fn=simple_loss_fn,
    train_loader=train_loader3,
    device=device,
    lr_scheduler=lr_scheduler
)

state3 = TrainerState(epoch=0)
initial_lr = optimizer3.param_groups[0]['lr']
print(f"初始学习率: {initial_lr}")

loop3.train_one_epoch(state3)
updated_lr = optimizer3.param_groups[0]['lr']
print(f"更新后学习率: {updated_lr}")

assert updated_lr < initial_lr
print("✅ 测试 3 通过: 学习率调度器正常工作")


# 测试 4: MixedPrecisionTrainingLoop (仅在 CUDA 可用时测试)
if torch.cuda.is_available():
    print("\n[测试 4] MixedPrecisionTrainingLoop - 混合精度训练")
    print("-" * 60)
    
    model4 = SimpleModel().to(device)
    optimizer4 = optim.SGD(model4.parameters(), lr=0.01)
    train_loader4 = create_fake_data(num_samples=50, batch_size=10)
    
    loop4 = MixedPrecisionTrainingLoop(
        model=model4,
        optimizer=optimizer4,
        loss_fn=simple_loss_fn,
        train_loader=train_loader4,
        device=device
    )
    
    state4 = TrainerState(epoch=0)
    print("开始混合精度训练...")
    metrics4 = loop4.train_one_epoch(state4)
    
    print(f"训练完成！")
    print(f"  - 平均损失: {metrics4['loss']:.4f}")
    assert 'loss' in metrics4
    assert hasattr(loop4, 'scaler')
    print("✅ 测试 4 通过: MixedPrecisionTrainingLoop 正常工作")
else:
    print("\n[测试 4] 跳过 MixedPrecisionTrainingLoop (需要 CUDA)")


# 测试 5: before_epoch 和 after_epoch 钩子
print("\n[测试 5] 钩子方法测试")
print("-" * 60)

class CustomLoop(StandardTrainingLoop):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.before_called = False
        self.after_called = False
    
    def before_epoch(self, state):
        self.before_called = True
        print("  ✓ before_epoch 被调用")
    
    def after_epoch(self, state, epoch_metrics):
        super().after_epoch(state, epoch_metrics)
        self.after_called = True
        print("  ✓ after_epoch 被调用")

model5 = SimpleModel().to(device)
optimizer5 = optim.SGD(model5.parameters(), lr=0.01)
train_loader5 = create_fake_data(num_samples=30, batch_size=10)

loop5 = CustomLoop(
    model=model5,
    optimizer=optimizer5,
    loss_fn=simple_loss_fn,
    train_loader=train_loader5,
    device=device
)

state5 = TrainerState(epoch=0)
print("训练 epoch (测试钩子)...")
loop5.train_one_epoch(state5)

assert loop5.before_called
assert loop5.after_called
print("✅ 测试 5 通过: 钩子方法正常工作")


print("\n" + "=" * 60)
print("✅ 所有测试通过！TrainingLoop 实现正确")
print("=" * 60)
print("\n关键功能:")
print("  ✓ StandardTrainingLoop - 标准训练循环")
print("  ✓ train_step() - 单步训练 (前向、反向、更新)")
print("  ✓ train_one_epoch() - Epoch 训练 (迭代 + 指标聚合)")
print("  ✓ 学习率调度器集成")
if torch.cuda.is_available():
    print("  ✓ MixedPrecisionTrainingLoop - 混合精度训练")
print("  ✓ before_epoch / after_epoch 钩子")
