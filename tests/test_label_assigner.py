import torch
import pytest
from src.evaluater.label_assigner import SimOTAAssigner

@pytest.fixture
def assigner():
    return SimOTAAssigner(num_classes=5, center_radius=2.5)

@pytest.fixture
def sample_data():
    """提供一个批次为2的样本数据。"""
    bs = 2
    num_priors = 100
    num_classes = 5
    
    priors = torch.rand(num_priors, 2) * 640
    strides = torch.ones(num_priors, 1) * 8
    
    pred_bboxes = torch.rand(bs, num_priors, 4) * 640
    pred_cls = torch.randn(bs, num_priors, num_classes)
    
    # 图1: 2个GT
    gt_bboxes_1 = torch.tensor([[100, 100, 20, 20], [200, 200, 30, 30]], dtype=torch.float)
    gt_classes_1 = torch.tensor([0, 1], dtype=torch.long)
    
    # 图2: 0个GT
    gt_bboxes_2 = torch.empty((0, 4), dtype=torch.float)
    gt_classes_2 = torch.empty((0,), dtype=torch.long)
    
    gt_bboxes_batch = [gt_bboxes_1, gt_bboxes_2]
    gt_classes_batch = [gt_classes_1, gt_classes_2]
    
    return priors, strides, pred_bboxes, pred_cls, gt_bboxes_batch, gt_classes_batch

def test_simota_assigner_smoke(assigner, sample_data):
    """基本冒烟测试，确保assign方法能正常运行。"""
    priors, strides, pred_bboxes, pred_cls, gt_bboxes_batch, gt_classes_batch = sample_data
    
    fg_mask, matched_gt_classes, matched_gt_bboxes = assigner.assign(
        priors, strides, pred_bboxes, pred_cls, gt_bboxes_batch, gt_classes_batch
    )
    
    assert fg_mask.shape == (pred_bboxes.shape[0], pred_bboxes.shape[1])
    assert fg_mask.dtype == torch.bool
    
    num_fg = fg_mask.sum()
    assert matched_gt_classes.shape == (num_fg,)
    assert matched_gt_bboxes.shape == (num_fg, 4)
    assert matched_gt_classes.dtype == torch.long
    assert matched_gt_bboxes.dtype == torch.float

def test_no_ground_truth(assigner):
    """测试当批次中所有图像都没有GT时的情况。"""
    bs = 2
    num_priors = 100
    num_classes = 5
    
    priors = torch.rand(num_priors, 2)
    strides = torch.ones(num_priors, 1)
    pred_bboxes = torch.rand(bs, num_priors, 4)
    pred_cls = torch.randn(bs, num_priors, num_classes)
    
    gt_bboxes_batch = [torch.empty((0, 4)), torch.empty((0, 4))]
    gt_classes_batch = [torch.empty((0,)), torch.empty((0,))]
    
    fg_mask, matched_gt_classes, matched_gt_bboxes = assigner.assign(
        priors, strides, pred_bboxes, pred_cls, gt_bboxes_batch, gt_classes_batch
    )
    
    assert fg_mask.sum() == 0
    assert matched_gt_classes.numel() == 0
    assert matched_gt_bboxes.numel() == 0

def test_no_candidates(assigner):
    """测试当没有候选框被初步筛选出来时的情况。"""
    priors = torch.tensor([[1000, 1000], [1100, 1100]], dtype=torch.float) # 远离GT
    strides = torch.ones(2, 1) * 8
    pred_bboxes = torch.rand(1, 2, 4)
    pred_cls = torch.randn(1, 2, 5)
    
    gt_bboxes = torch.tensor([[10, 10, 5, 5]], dtype=torch.float)
    gt_classes = torch.tensor([0], dtype=torch.long)
    
    fg_mask, matched_gt_classes, matched_gt_bboxes = assigner.assign(
        priors, strides, pred_bboxes, pred_cls, [gt_bboxes], [gt_classes]
    )
    
    assert fg_mask.sum() == 0
    assert matched_gt_classes.numel() == 0
    assert matched_gt_bboxes.numel() == 0

def test_invalid_class_id(assigner):
    """测试当GT类别ID无效时（例如-1或超出范围），分配器是否能健壮处理。"""
    priors = torch.rand(100, 2) * 100
    strides = torch.ones(100, 1) * 8
    pred_bboxes = torch.rand(1, 100, 4)
    pred_cls = torch.randn(1, 100, 5)
    
    # 一个有效GT，一个无效GT
    gt_bboxes = torch.tensor([[50, 50, 10, 10], [70, 70, 10, 10]], dtype=torch.float)
    gt_classes = torch.tensor([2, -1], dtype=torch.long) # class -1 是无效的
    
    fg_mask, matched_gt_classes, matched_gt_bboxes = assigner.assign(
        priors, strides, pred_bboxes, pred_cls, [gt_bboxes], [gt_classes]
    )
    
    # 应该只为有效的GT分配了前景
    assert fg_mask.sum() > 0
    # 匹配到的类别ID不应包含无效ID
    assert (matched_gt_classes >= 0).all() and (matched_gt_classes < assigner.num_classes).all()

def test_dynamic_k_clamp(assigner):
    """测试当dynamic_k计算值大于候选框数量时，是否能正确裁剪。"""
    num_candidates = 5
    priors = torch.rand(num_candidates, 2)
    strides = torch.ones(num_candidates, 1)
    pred_bboxes = torch.rand(1, num_candidates, 4)
    pred_cls = torch.randn(1, num_candidates, 5)
    
    # GT与所有候选框都有很高的IoU，使得dynamic_k理论上会很大
    gt_bboxes = torch.tensor([[0.5, 0.5, 1, 1]], dtype=torch.float) * 100
    gt_classes = torch.tensor([0], dtype=torch.long)
    
    # 伪造一个dynamic_k计算逻辑，使其返回一个大于num_candidates的值
    # 这里通过模拟_dynamic_k_matching的行为来测试
    cost = torch.rand(1, num_candidates)
    # 让所有iou都很大
    pair_wise_ious = torch.full((1, num_candidates), 0.9) 
    
    # 期望dynamic_k会是 floor(10*0.9)=9，但候选框只有5个，所以k应该被clamp到5
    # 内部调用，非公开API，仅为测试
    matching_matrix = assigner._dynamic_k_matching(cost, pair_wise_ious)

    # 应该有k个匹配，且k<=num_candidates
    num_matches = matching_matrix.sum()

    # 重新计算dynamic_k以供断言
    n_candidate_k = min(10, num_candidates)
    topk_ious, _ = torch.topk(pair_wise_ious, n_candidate_k, dim=1)
    dynamic_k = torch.clamp(topk_ious.sum(1).int(), min=1)

    assert num_matches > 0
    assert num_matches <= num_candidates
    assert num_matches == min(dynamic_k.item(), num_candidates)
