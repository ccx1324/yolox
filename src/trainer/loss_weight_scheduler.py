# -*- coding: utf-8 -*-
# @Time    : 2025/11/2
# @Author  : GitHub Copilot
import math
from abc import ABC, abstractmethod
from typing import Dict, List


class LossWeightScheduler(ABC):
    """
    损失权重调度器的抽象基类。
    """

    def __init__(self, loss_names: List[str]):
        self.loss_names = loss_names

    @abstractmethod
    def get_weights(self, epoch: int, step: int) -> Dict[str, float]:
        """
        根据当前的 epoch 和 step 获取各项损失的权重。

        Args:
            epoch (int): 当前的训练轮次。
            step (int): 当前的训练步数。

        Returns:
            Dict[str, float]: 一个字典，key 为损失名称，value 为对应的权重。
        """
        raise NotImplementedError


class ConstantScheduler(LossWeightScheduler):
    """
    恒定权重调度器。
    """

    def __init__(self, loss_names: List[str], weights: Dict[str, float]):
        super().__init__(loss_names)
        self.weights = {name: weights.get(name, 1.0) for name in self.loss_names}

    def get_weights(self, epoch: int, step: int) -> Dict[str, float]:
        return self.weights


class StepScheduler(LossWeightScheduler):
    """
    步进权重调度器。在指定的 epoch 调整权重。
    """

    def __init__(self, loss_names: List[str], milestones: List[int], weight_groups: List[Dict[str, float]]):
        super().__init__(loss_names)
        if len(milestones) + 1 != len(weight_groups):
            raise ValueError("权重组的数量必须比里程碑的数量多一个")
        self.milestones = milestones
        self.weight_groups = weight_groups

    def get_weights(self, epoch: int, step: int) -> Dict[str, float]:
        group_idx = 0
        for milestone in self.milestones:
            if epoch >= milestone:
                group_idx += 1
            else:
                break
        
        current_weights = self.weight_groups[group_idx]
        return {name: current_weights.get(name, 1.0) for name in self.loss_names}


class LinearScheduler(LossWeightScheduler):
    """
    线性权重调度器。权重在指定的 epoch 范围内线性变化。
    """

    def __init__(self, loss_names: List[str], start_weights: Dict[str, float], end_weights: Dict[str, float], total_epochs: int):
        super().__init__(loss_names)
        self.start_weights = start_weights
        self.end_weights = end_weights
        self.total_epochs = total_epochs

    def get_weights(self, epoch: int, step: int) -> Dict[str, float]:
        if epoch >= self.total_epochs:
            return {name: self.end_weights.get(name, 1.0) for name in self.loss_names}

        weights = {}
        for name in self.loss_names:
            start_w = self.start_weights.get(name, 1.0)
            end_w = self.end_weights.get(name, 1.0)
            weights[name] = start_w + (end_w - start_w) * (epoch / self.total_epochs)
        return weights


class CosineScheduler(LossWeightScheduler):
    """
    余弦退火权重调度器。
    """

    def __init__(self, loss_names: List[str], start_weights: Dict[str, float], end_weights: Dict[str, float], total_epochs: int):
        super().__init__(loss_names)
        self.start_weights = start_weights
        self.end_weights = end_weights
        self.total_epochs = total_epochs

    def get_weights(self, epoch: int, step: int) -> Dict[str, float]:
        if epoch >= self.total_epochs:
            return {name: self.end_weights.get(name, 1.0) for name in self.loss_names}

        weights = {}
        for name in self.loss_names:
            start_w = self.start_weights.get(name, 1.0)
            end_w = self.end_weights.get(name, 1.0)
            # 余弦退火公式
            weights[name] = end_w + 0.5 * (start_w - end_w) * (1 + math.cos(math.pi * epoch / self.total_epochs))
        return weights
