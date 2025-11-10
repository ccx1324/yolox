import pytest
import torch
import tempfile
import os
from src.models import create_yolox_model
from src.inference.predictor import Predictor


@pytest.fixture
def predictor_setup():
    """准备测试所需的基础环境"""
    num_classes = 20
    device = 'cpu'
    batch_size = 2
    input_size = (640, 640)
    
    # 创建一个模型
    model = create_yolox_model('yolox-s', num_classes=num_classes)
    
    return {
        'num_classes': num_classes,
        'device': device,
        'batch_size': batch_size,
        'input_size': input_size,
        'model': model
    }


def test_predictor_with_model(predictor_setup):
    """
    测试使用已有模型初始化 Predictor (场景一：训练中的评估)
    """
    model = predictor_setup['model']
    device = predictor_setup['device']
    
    # 使用模型初始化 Predictor
    predictor = Predictor(
        model=model,
        device=device,
        conf_thresh=0.25,
        nms_thresh=0.45
    )
    
    # 验证初始化
    assert predictor.model is model
    assert predictor.device == device
    assert predictor.num_classes == predictor_setup['num_classes']
    print(f"✓ Predictor initialized with model, num_classes={predictor.num_classes}")


def test_predictor_inference(predictor_setup):
    """
    测试 Predictor 的推理功能
    """
    model = predictor_setup['model']
    device = predictor_setup['device']
    batch_size = predictor_setup['batch_size']
    input_size = predictor_setup['input_size']
    
    # 初始化 Predictor
    predictor = Predictor(model=model, device=device)
    
    # 创建虚拟输入
    dummy_images = torch.randn(batch_size, 3, *input_size)
    
    # 执行推理
    detections = predictor(dummy_images)
    
    # 验证输出格式
    assert isinstance(detections, list), "输出应该是一个列表"
    assert len(detections) == batch_size, f"输出列表长度应该等于 batch_size ({batch_size})"
    
    # 检查每个检测结果
    for i, det in enumerate(detections):
        if det is not None:
            assert isinstance(det, torch.Tensor), f"检测结果 {i} 应该是 Tensor 或 None"
            assert det.dim() == 2, f"检测结果 {i} 应该是 2D 张量"
            assert det.shape[1] == 6, f"检测结果 {i} 的第二维应该是 6 [x1, y1, x2, y2, score, class_id]"
            print(f"  Image {i}: {det.shape[0]} detections")
        else:
            print(f"  Image {i}: No detections")
    
    print("✓ Predictor inference completed successfully")


def test_predictor_with_checkpoint(predictor_setup):
    """
    测试使用 checkpoint 初始化 Predictor (场景二：独立推理)
    """
    model = predictor_setup['model']
    num_classes = predictor_setup['num_classes']
    device = predictor_setup['device']
    
    # 创建临时目录和保存模型
    with tempfile.TemporaryDirectory() as tmpdir:
        checkpoint_path = os.path.join(tmpdir, "test_model.pth")
        torch.save(model.state_dict(), checkpoint_path)
        
        # 准备类别名称
        class_names = [f'class_{i}' for i in range(num_classes)]
        
        # 使用 checkpoint 初始化 Predictor
        predictor = Predictor(
            model_path=checkpoint_path,
            model_name='yolox-s',
            class_names=class_names,
            device=device
        )
        
        # 验证初始化
        assert predictor.num_classes == num_classes
        assert predictor.class_names == class_names
        assert predictor.device == device
        print(f"✓ Predictor initialized with checkpoint, num_classes={predictor.num_classes}")


def test_predictor_priors_caching(predictor_setup):
    """
    测试 Predictor 的 priors 缓存机制
    """
    model = predictor_setup['model']
    device = predictor_setup['device']
    input_size = predictor_setup['input_size']
    
    predictor = Predictor(model=model, device=device)
    
    # 第一次推理 - 应该生成 priors
    dummy_images = torch.randn(1, 3, *input_size)
    _ = predictor(dummy_images)
    
    cache_size_after_first = len(predictor.priors_cache)
    assert cache_size_after_first > 0, "第一次推理后 priors 应该被缓存"
    
    # 第二次推理 - 应该使用缓存
    _ = predictor(dummy_images)
    cache_size_after_second = len(predictor.priors_cache)
    assert cache_size_after_second == cache_size_after_first, "第二次推理应该使用缓存的 priors"
    
    print(f"✓ Priors caching works correctly (cache size: {cache_size_after_first})")


def test_predictor_postprocess_integration(predictor_setup):
    """
    测试 Predictor 与 PostProcessor 的集成
    """
    model = predictor_setup['model']
    device = predictor_setup['device']
    batch_size = predictor_setup['batch_size']
    input_size = predictor_setup['input_size']
    
    # 初始化 Predictor (使用较低的置信度阈值以确保有检测结果)
    predictor = Predictor(
        model=model,
        device=device,
        conf_thresh=0.01,  # 非常低的阈值
        nms_thresh=0.45
    )
    
    # 创建虚拟输入
    dummy_images = torch.randn(batch_size, 3, *input_size)
    
    # 执行推理
    detections = predictor(dummy_images)
    
    # 验证后处理的结果
    for i, det in enumerate(detections):
        if det is not None:
            # 验证坐标范围 (应该在合理范围内)
            boxes = det[:, :4]
            scores = det[:, 4]
            class_ids = det[:, 5]
            
            assert torch.all(boxes >= 0), f"Image {i}: 边界框坐标不应该是负数"
            assert torch.all(scores >= 0) and torch.all(scores <= 1), f"Image {i}: 置信度应该在 [0, 1] 范围内"
            assert torch.all(class_ids >= 0) and torch.all(class_ids < predictor.num_classes), \
                f"Image {i}: 类别 ID 应该在 [0, {predictor.num_classes}) 范围内"
            
            print(f"  Image {i}: {det.shape[0]} detections, score range: [{scores.min():.3f}, {scores.max():.3f}]")
    
    print("✓ PostProcessor integration works correctly")


def test_predictor_different_input_sizes(predictor_setup):
    """
    测试 Predictor 对不同输入尺寸的适应性
    """
    model = predictor_setup['model']
    device = predictor_setup['device']
    
    predictor = Predictor(model=model, device=device)
    
    input_sizes = [(416, 416), (640, 640), (800, 800)]
    
    for size in input_sizes:
        dummy_images = torch.randn(1, 3, *size)
        detections = predictor(dummy_images)
        
        assert isinstance(detections, list), f"输入尺寸 {size}: 输出应该是列表"
        assert len(detections) == 1, f"输入尺寸 {size}: 输出列表长度应该是 1"
        print(f"✓ Input size {size}: inference successful")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
