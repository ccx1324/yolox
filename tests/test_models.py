import pytest
import torch
from src.models.yolo_head import YOLOBody

# 定义测试参数，可以轻松切换不同大小的模型进行测试
@pytest.mark.parametrize("phi, num_classes, input_shape", [
    ('s', 20, (2, 3, 640, 640)),
    ('m', 80, (1, 3, 416, 416)),
])
def test_yolo_body_output_shapes(phi, num_classes, input_shape):
    """
    测试YOLOBody在训练和推理模式下的输出形状是否正确。
    
    注意：在重构后的架构中，模型在训练和推理模式下都返回相同格式：
    一个包含3个原始特征图的列表 [B, C, H, W]
    """
    # 1. 环境准备
    batch_size, _, height, width = input_shape
    dummy_input = torch.randn(input_shape)
    model = YOLOBody(num_classes=num_classes, phi=phi)

    # 计算预期的特征图形状
    strides = [8, 16, 32]
    expected_channels = 5 + num_classes

    # 2. 训练模式测试
    model.train()
    with torch.no_grad():
        train_output = model(dummy_input)

    # 2.1. 验证训练模式输出类型和长度
    # 重构后：训练模式也返回特征图列表
    assert isinstance(train_output, list), "训练模式下输出应为list"
    assert len(train_output) == 3, f"训练模式应返回3个特征图，实际返回 {len(train_output)} 个"
    
    # 2.2. 验证每个特征图的形状
    for i, feature_map in enumerate(train_output):
        stride = strides[i]
        expected_h, expected_w = height // stride, width // stride
        expected_shape = (batch_size, expected_channels, expected_h, expected_w)
        assert feature_map.shape == expected_shape, \
            f"训练模式第 {i+1} 个特征图形状错误，应为 {expected_shape}，实际为 {feature_map.shape}"

    # 3. 推理模式测试
    model.eval()
    with torch.no_grad():
        inference_output = model(dummy_input)

    # 3.1. 验证推理模式输出类型和长度
    # 预期输出是一个包含3个特征图输出的列表
    assert isinstance(inference_output, list), "推理模式下输出应为list"
    assert len(inference_output) == 3, f"推理模式应返回3个特征图，实际返回 {len(inference_output)} 个"

    # 3.2. 验证每个特征图的形状
    # 预期形状: [Batch, 5 + Num_Classes, H, W]
    for i, feature_map in enumerate(inference_output):
        stride = strides[i]
        expected_h, expected_w = height // stride, width // stride
        expected_shape = (batch_size, expected_channels, expected_h, expected_w)
        assert feature_map.shape == expected_shape, \
            f"推理模式第 {i+1} 个特征图形状错误，应为 {expected_shape}，实际为 {feature_map.shape}"

def test_yolo_body_creation():
    """
    测试所有支持的YOLOBody模型是否都能成功创建。
    """
    supported_phis = ['nano', 'tiny', 's', 'm', 'l', 'x']
    num_classes = 80
    for phi in supported_phis:
        try:
            model = YOLOBody(num_classes=num_classes, phi=phi)
            assert model is not None, f"创建YOLOBody(phi='{phi}')失败"
        except Exception as e:
            pytest.fail(f"创建YOLOBody(phi='{phi}')时抛出异常: {e}")
