import torch
import pytest
import sys
import os

# 将项目根目录添加到 sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.evaluater.loss import YOLOXLoss

@pytest.fixture
def loss_setup():
    """
    提供测试所需的基本配置和模拟数据。
    """
    batch_size = 2
    num_classes = 10
    strides = [8, 16, 32]
    input_size = 640
    
    # 1. 初始化损失函数
    loss_fn = YOLOXLoss(num_classes=num_classes, strides=strides)
    
    # 2. 创建模拟的模型输出（原始特征图列表）
    # 模型现在返回三个尺度的原始特征图: [B, C, H, W]
    # C = 5 + num_classes (cx_offset, cy_offset, w, h, obj, cls_0, ..., cls_C-1)
    mock_outputs = []
    num_priors_total = 0
    for stride in strides:
        h, w = input_size // stride, input_size // stride
        num_priors_total += h * w
        # 创建原始特征图（未解码）
        feat = torch.randn(batch_size, 5 + num_classes, h, w)
        mock_outputs.append(feat)
    
    # 3. 创建模拟的真实标签
    # 格式: [img_idx, class_idx, cx, cy, w, h]
    # 确保坐标和尺寸在 (0, 1) 范围内
    mock_labels = torch.tensor([
        # 图像 0 的标签
        [0, 1, 0.5, 0.5, 0.2, 0.2],
        [0, 2, 0.3, 0.4, 0.1, 0.15],
        # 图像 1 的标签
        [1, 5, 0.7, 0.6, 0.25, 0.25],
    ], dtype=torch.float32)

    return {
        "loss_fn": loss_fn,
        "outputs": mock_outputs,
        "labels": mock_labels,
        "batch_size": batch_size,
        "num_classes": num_classes,
        "num_priors": num_priors_total,
    }

def test_yolox_loss_forward(loss_setup):
    """
    测试 YOLOXLoss 的前向传播是否能正常计算损失。
    """
    loss_fn = loss_setup["loss_fn"]
    outputs = loss_setup["outputs"]
    labels = loss_setup["labels"]
    
    # 3. 创建模拟的真实标签
    # YOLOXLoss 期望的格式: [B, max_gt, 5], 其中 5 是 (cls, cx, cy, w, h)
    # 使用 -1 填充
    batch_size = loss_setup["batch_size"]
    labels = loss_setup["labels"] # 原始格式 [num_total_gt, 6]
    
    # 找到每张图片最多的GT数量
    max_gt = 0
    for i in range(batch_size):
        num_gt_img = (labels[:, 0] == i).sum()
        if num_gt_img > max_gt:
            max_gt = num_gt_img
            
    # 构建填充后的 targets 张量
    padded_labels = torch.full((batch_size, max_gt, 5), -1.0, dtype=torch.float32)
    for i in range(batch_size):
        img_labels = labels[labels[:, 0] == i, 1:] # 提取 [cls, cx, cy, w, h]
        if img_labels.numel() > 0:
            padded_labels[i, :img_labels.shape[0]] = img_labels

    # 计算损失
    loss_stats = loss_fn(outputs, padded_labels)
    loss = loss_stats["total_loss"]
    
    # 断言1: 损失是一个标量
    assert loss.dim() == 0, f"损失应该是标量，但得到的形状为 {loss.shape}"
    
    # 断言2: 损失值应为正数
    assert loss.item() > 0, f"损失值应该是正数，但得到 {loss.item()}"
    
    # 断言3: 损失值是一个有效的浮点数
    assert not torch.isnan(loss), "损失值不应为 NaN"
    assert not torch.isinf(loss), "损失值不应为无穷大"

    # 断言4: 返回的字典应包含所有损失项
    assert "loss_cls" in loss_stats
    assert "loss_iou" in loss_stats
    assert "loss_obj" in loss_stats

def test_yolox_loss_no_labels(loss_setup):
    """
    测试当没有真实标签时，损失是否只计算了obj_loss。
    """
    loss_fn = loss_setup["loss_fn"]
    outputs = loss_setup["outputs"]
    batch_size = loss_setup["batch_size"]
    
    # 使用一个空的标签张量
    no_labels = torch.full((batch_size, 1, 5), -1.0, dtype=torch.float32)
    
    loss_stats = loss_fn(outputs, no_labels)
    loss = loss_stats["total_loss"]
    
    assert loss.dim() == 0
    assert loss.item() > 0
    # 在没有GT的情况下，iou_loss 和 cls_loss 应该为0
    assert loss_stats["loss_iou"] == 0
    assert loss_stats["loss_cls"] == 0
    # 此时，总损失完全由 objectness loss 构成。
    # 前面的断言已经验证了 iou 和 cls 损失为0，这就足够了。

    assert not torch.isnan(loss) and not torch.isinf(loss)

def test_get_assignments(loss_setup):
    """
    单独测试 SimOTA 标签分配逻辑 (_assign_labels)。
    """
    loss_fn = loss_setup["loss_fn"]
    outputs = loss_setup["outputs"]  # 现在是特征图列表
    labels = loss_setup["labels"]
    batch_size = loss_setup["batch_size"]
    num_priors = loss_setup["num_priors"]
    num_classes = loss_setup["num_classes"]

    # --- 准备 _assign_labels 的输入 ---
    # 首先需要解码和展平特征图
    preds, priors, expanded_strides = loss_fn._decode_and_flatten_preds(outputs)
    pred_bboxes = preds[..., :4]
    pred_cls = preds[..., 5:]
    
    gt_bboxes_batch = []
    gt_classes_batch = []
    for i in range(batch_size):
        valid_mask = labels[:, 0] == i
        gt_bboxes = labels[valid_mask, 2:]
        gt_classes = labels[valid_mask, 1].long()
        gt_bboxes_batch.append(gt_bboxes)
        gt_classes_batch.append(gt_classes)

    # --- 调用内部方法 ---
    (
        fg_mask,
        matched_gt_classes,
        matched_gt_bboxes,
    ) = loss_fn.label_assigner.assign(
        priors=priors,
        strides=expanded_strides,
        pred_bboxes=pred_bboxes,
        pred_cls=pred_cls,
        gt_bboxes_batch=gt_bboxes_batch,
        gt_classes_batch=gt_classes_batch,
    )
    
    num_fg = fg_mask.sum()

    # 断言1: 分配的前景样本数量应该大于0，因为我们提供了GT
    assert num_fg > 0, "对于有GT的图像，SimOTA应该分配至少一个前景样本"
    
    # 断言2: 返回的张量形状应该正确
    assert fg_mask.shape == (batch_size, num_priors)
    assert matched_gt_classes.shape[0] == num_fg
    assert matched_gt_bboxes.shape[0] == num_fg
    assert matched_gt_bboxes.shape[1] == 4
    
    # 断言3: 匹配到的类别索引应该在有效范围内
    assert matched_gt_classes.max().item() < num_classes
    assert matched_gt_classes.min().item() >= 0

