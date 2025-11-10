import torch
from src.evaluater import YOLOXLoss
from src.models import create_yolox_model

def main():
    # --- 1. 初始化 ---
    num_classes = 10
    batch_size = 2
    num_gts = 5  # 每张图片最多有多少个GT
    
    # 创建模型
    model = create_yolox_model("yolox-s", num_classes=num_classes)
    model.train() # 确保模型在训练模式，以便输出解码前的特征图
    
    # 创建损失函数
    loss_fn = YOLOXLoss(num_classes=num_classes)
    
    print("--- Initialization ---")
    print(f"Num Classes: {num_classes}, Batch Size: {batch_size}")
    print("Model and Loss function created successfully.")
    print("----------------------\n")

    # --- 2. 准备虚拟数据 ---
    # 模拟输入图像
    dummy_images = torch.randn(batch_size, 3, 640, 640)
    
    # 模拟真实标签 [B, max_gt, 5]
    # (cls_id, cx, cy, w, h)
    dummy_targets = torch.full((batch_size, num_gts, 5), -1.0)
    
    # 为第一张图片添加2个GT
    dummy_targets[0, 0, :] = torch.tensor([1, 0.5, 0.5, 0.2, 0.2]) # cls=1
    dummy_targets[0, 1, :] = torch.tensor([3, 0.3, 0.4, 0.1, 0.3]) # cls=3
    
    # 为第二张图片添加1个GT
    dummy_targets[1, 0, :] = torch.tensor([5, 0.7, 0.7, 0.15, 0.15]) # cls=5
    
    print("--- Dummy Data ---")
    print(f"Input images shape: {dummy_images.shape}")
    print(f"Targets shape: {dummy_targets.shape}")
    print("------------------\n")

    # --- 3. 计算损失 ---
    # 模型现在返回原始特征图列表
    dummy_outputs = model(dummy_images)
    
    # 损失函数接收原始特征图列表和目标
    loss_stats = loss_fn(dummy_outputs, dummy_targets)
    
    print("--- Loss Calculation ---")
    print(f"Total Loss: {loss_stats['loss']:.4f}")
    print(f"  - Classification Loss: {loss_stats['loss_cls']:.4f}")
    print(f"  - IoU Loss: {loss_stats['loss_iou']:.4f}")
    print(f"  - Objectness Loss: {loss_stats['loss_obj']:.4f}")
    print("------------------------\n")
    
    # --- 4. 反向传播 (示例) ---
    print("--- Backward Pass (Example) ---")
    total_loss = loss_stats['loss']
    # 在实际训练中会执行:
    # optimizer.zero_grad()
    # total_loss.backward()
    # optimizer.step()
    print("Backward pass would be performed on the total loss.")
    print("-----------------------------\n")
    
    print("Loss demo finished successfully.")

if __name__ == "__main__":
    main()
