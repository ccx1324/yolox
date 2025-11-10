# -*- coding: utf-8 -*-
# @Time    : 2025/11/2
# @Author  : GitHub Copilot
import pytest
from typing import Dict, List
from src.trainer.loss_weight_scheduler import (
    ConstantScheduler,
    StepScheduler,
    LinearScheduler,
    CosineScheduler,
)

LOSS_NAMES = ["loss_cls", "loss_iou", "loss_obj"]

def test_constant_scheduler():
    weights = {"loss_cls": 0.5, "loss_iou": 2.0}
    scheduler = ConstantScheduler(loss_names=LOSS_NAMES, weights=weights)
    
    # 检查默认权重是否为 1.0
    expected_weights = {"loss_cls": 0.5, "loss_iou": 2.0, "loss_obj": 1.0}
    
    assert scheduler.get_weights(epoch=0, step=0) == expected_weights
    assert scheduler.get_weights(epoch=10, step=100) == expected_weights

def test_step_scheduler():
    milestones = [5, 10]
    weight_groups = [
        {"loss_cls": 1.0, "loss_iou": 1.0}, # epoch < 5
        {"loss_cls": 0.5, "loss_iou": 2.0, "loss_obj": 0.8}, # 5 <= epoch < 10
        {"loss_cls": 0.1, "loss_iou": 3.0}, # epoch >= 10
    ]
    scheduler = StepScheduler(loss_names=LOSS_NAMES, milestones=milestones, weight_groups=weight_groups)

    # Epoch 0
    weights_epoch_0 = scheduler.get_weights(epoch=0, step=0)
    assert weights_epoch_0 == {"loss_cls": 1.0, "loss_iou": 1.0, "loss_obj": 1.0}

    # Epoch 5
    weights_epoch_5 = scheduler.get_weights(epoch=5, step=100)
    assert weights_epoch_5 == {"loss_cls": 0.5, "loss_iou": 2.0, "loss_obj": 0.8}

    # Epoch 9
    weights_epoch_9 = scheduler.get_weights(epoch=9, step=200)
    assert weights_epoch_9 == {"loss_cls": 0.5, "loss_iou": 2.0, "loss_obj": 0.8}

    # Epoch 10
    weights_epoch_10 = scheduler.get_weights(epoch=10, step=300)
    assert weights_epoch_10 == {"loss_cls": 0.1, "loss_iou": 3.0, "loss_obj": 1.0}

    # Epoch 11
    weights_epoch_11 = scheduler.get_weights(epoch=11, step=400)
    assert weights_epoch_11 == {"loss_cls": 0.1, "loss_iou": 3.0, "loss_obj": 1.0}

def test_step_scheduler_invalid_config():
    with pytest.raises(ValueError):
        StepScheduler(loss_names=LOSS_NAMES, milestones=[5], weight_groups=[{}, {}, {}])

def test_linear_scheduler():
    start_weights = {"loss_cls": 1.0, "loss_iou": 0.5}
    end_weights = {"loss_cls": 0.1, "loss_iou": 1.5, "loss_obj": 0.9}
    total_epochs = 10
    scheduler = LinearScheduler(
        loss_names=LOSS_NAMES,
        start_weights=start_weights,
        end_weights=end_weights,
        total_epochs=total_epochs
    )

    # Epoch 0
    weights_epoch_0 = scheduler.get_weights(epoch=0, step=0)
    assert weights_epoch_0["loss_cls"] == pytest.approx(1.0)
    assert weights_epoch_0["loss_iou"] == pytest.approx(0.5)
    assert weights_epoch_0["loss_obj"] == pytest.approx(1.0) # 默认起始为1.0

    # Epoch 5 (midpoint)
    weights_epoch_5 = scheduler.get_weights(epoch=5, step=100)
    assert weights_epoch_5["loss_cls"] == pytest.approx(1.0 + (0.1 - 1.0) * 0.5) # 0.55
    assert weights_epoch_5["loss_iou"] == pytest.approx(0.5 + (1.5 - 0.5) * 0.5) # 1.0
    assert weights_epoch_5["loss_obj"] == pytest.approx(1.0 + (0.9 - 1.0) * 0.5) # 0.95

    # Epoch 10 (end)
    weights_epoch_10 = scheduler.get_weights(epoch=10, step=200)
    assert weights_epoch_10["loss_cls"] == pytest.approx(0.1)
    assert weights_epoch_10["loss_iou"] == pytest.approx(1.5)
    assert weights_epoch_10["loss_obj"] == pytest.approx(0.9)
    
    # Epoch 11 (past end)
    weights_epoch_11 = scheduler.get_weights(epoch=11, step=220)
    assert weights_epoch_11 == end_weights

def test_cosine_scheduler():
    start_weights = {"loss_cls": 1.0, "loss_iou": 0.0}
    end_weights = {"loss_cls": 0.0, "loss_iou": 1.0, "loss_obj": 0.5}
    total_epochs = 10
    scheduler = CosineScheduler(
        loss_names=LOSS_NAMES,
        start_weights=start_weights,
        end_weights=end_weights,
        total_epochs=total_epochs
    )
    import math

    # Epoch 0
    weights_epoch_0 = scheduler.get_weights(epoch=0, step=0)
    # cos(0) = 1 -> end + 0.5 * (start - end) * 2 = start
    assert weights_epoch_0["loss_cls"] == pytest.approx(1.0)
    assert weights_epoch_0["loss_iou"] == pytest.approx(0.0)
    assert weights_epoch_0["loss_obj"] == pytest.approx(1.0) # 默认起始为1.0

    # Epoch 5 (midpoint)
    weights_epoch_5 = scheduler.get_weights(epoch=5, step=100)
    # cos(pi/2) = 0 -> end + 0.5 * (start - end) * 1 = 0.5 * (start + end)
    assert weights_epoch_5["loss_cls"] == pytest.approx(0.5 * (1.0 + 0.0)) # 0.5
    assert weights_epoch_5["loss_iou"] == pytest.approx(0.5 * (0.0 + 1.0)) # 0.5
    assert weights_epoch_5["loss_obj"] == pytest.approx(0.5 * (1.0 + 0.5)) # 0.75

    # Epoch 10 (end)
    weights_epoch_10 = scheduler.get_weights(epoch=10, step=200)
    # cos(pi) = -1 -> end + 0.5 * (start - end) * 0 = end
    assert weights_epoch_10["loss_cls"] == pytest.approx(0.0)
    assert weights_epoch_10["loss_iou"] == pytest.approx(1.0)
    assert weights_epoch_10["loss_obj"] == pytest.approx(0.5)

    # Epoch 11 (past end)
    weights_epoch_11 = scheduler.get_weights(epoch=11, step=220)
    assert weights_epoch_11 == end_weights
