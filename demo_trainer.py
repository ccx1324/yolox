import torch
from src.trainer import TrainerBuilder

# 一个虚拟的 DataLoader，用于演示
class FakeDataLoader:
    def __init__(self, num_batches=10, batch_size=2, num_classes=20, device='cpu'):
        self.num_batches = num_batches
        self.batch_size = batch_size
        self.num_classes = num_classes
        self.device = device
        self.count = 0

    def __iter__(self):
        self.count = 0
        return self

    def __next__(self):
        if self.count < self.num_batches:
            self.count += 1
            # 模拟图像数据
            images = torch.randn(self.batch_size, 3, 640, 640, device=self.device)
            
            # 模拟目标数据 (格式为 [B, max_gt, 5])
            targets = torch.full((self.batch_size, 5, 5), -1.0, device=self.device)
            # 为每张图添加一个GT
            for i in range(self.batch_size):
                cls_id = torch.randint(0, self.num_classes, (1,)).float()
                cx = torch.rand(1) * 0.8 + 0.1
                cy = torch.rand(1) * 0.8 + 0.1
                w = torch.rand(1) * 0.2 + 0.05
                h = torch.rand(1) * 0.2 + 0.05
                targets[i, 0, :] = torch.cat([cls_id, cx, cy, w, h])
            
            return images, targets
        else:
            raise StopIteration

    def __len__(self):
        return self.num_batches

def main():
    # 1. 创建一个符合 TrainerBuilder 期望的、完整的配置字典
    # 'class' 字段需要提供完整的 Python 导入路径
    config = {
        'model': {
            'class': 'src.models.yolo_head.YOLOBody',
            'params': {'num_classes': 20, 'phi': 'tiny'}
        },
        'optimizer': {
            'class': 'torch.optim.Adam',
            'params': {'lr': 0.001, 'weight_decay': 5e-4}
        },
        'loss_fn': {
            'class': 'src.evaluater.loss.YOLOXLoss',
            'params': {'num_classes': 20}
        },
        'scheduler': {
            'class': 'torch.optim.lr_scheduler.CosineAnnealingLR',
            'params': {'T_max': 100}
        },
        'trainer': {
            'epochs': 5,
            'device': 'cpu',
            'eval_interval': 1,
            'use_amp': False
        },
        # 'train_loader' 和 'val_loader' 是必需的，但我们稍后会用 FakeDataLoader 覆盖
        'train_loader': {
            'name': 'fake' 
        },
        'val_loader': {
            'name': 'fake'
        }
    }

    # 2. 使用 TrainerBuilder 构建训练器
    builder = TrainerBuilder(config)

    # 3. 替换真实的 DataLoader 为虚拟的 DataLoader 以便演示
    print("Overriding dataloaders with fake data for demonstration.")
    device = config.get('trainer', {}).get('device', 'cpu')
    num_classes = config.get('model', {}).get('params', {}).get('num_classes', 20)
    
    builder.train_loader = FakeDataLoader(num_batches=10, batch_size=2, num_classes=num_classes, device=device)
    builder.val_loader = FakeDataLoader(num_batches=5, batch_size=2, num_classes=num_classes, device=device)
    
    # 4. 构建 Trainer 实例
    trainer = builder.build()
    
    print("\nTrainer built successfully. Starting training demo...")
    print("="*50)

    # 5. 启动训练
    trainer.train()

    print("="*50)
    print("Training demo finished.")

if __name__ == "__main__":
    main()
