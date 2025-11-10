import torch
from abc import ABC, abstractmethod
from PIL import Image
import numpy as np
from torch.utils.data import DataLoader

class BaseDataloader(ABC):
    def __init__(self, dataset, batch_size, shuffle=True, num_workers=4):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.num_workers = num_workers
        self.data_loader = self._create_data_loader()

    def _collate_fn(self, batch):
        """
        默认的collate_fn，将批次中的图像和标注分离。
        此版本假定输入的图像已经是Tensor。
        """
        images, targets = zip(*batch)

        # images: tuple of tensors with shape (C, H, W) but H/W may vary.
        # 找到批次中最大的高和宽，然后对每张图像做 zero-padding 以便能够 stack。
        max_h = max([img.shape[1] for img in images])
        max_w = max([img.shape[2] for img in images])

        bsz = len(images)
        c = images[0].shape[0]
        padded = images[0].new_zeros((bsz, c, max_h, max_w))
        for i, img in enumerate(images):
            _, h, w = img.shape
            padded[i, :, :h, :w] = img

        # 确保targets是一个列表
        targets = list(targets)
        return padded, targets

    def _create_data_loader(self):
        from torch.utils.data import DataLoader
        return DataLoader(
            self.dataset,
            batch_size=self.batch_size,
            shuffle=self.shuffle,
            num_workers=self.num_workers,
            collate_fn=self._collate_fn
        )

    def __iter__(self):
        return iter(self.data_loader)

    def __len__(self):
        return len(self.data_loader)

class VOCDataloader(BaseDataloader):
    """如果VOC数据集需要特殊的批处理逻辑，可在此处重写_collate_fn"""
    pass

class COCODataloader(BaseDataloader):
    """如果COCO数据集需要特殊的批处理逻辑，可在此处重写_collate_fn"""
    pass


class PaddedCollateDataloader(BaseDataloader):
    """高性能的 Padded Collate DataLoader。

    返回格式:
        images: Tensor[B, C, max_H, max_W]
        targets: Tensor[B, max_gt, 5]  # (cls, cx, cy, w, h) 或项目约定的 box 格式

    填充值为 -1。该类兼容原有 BaseDataloader 的接口，且支持 pin_memory, prefetch_factor, persistent_workers 等参数。
    """

    def __init__(
        self,
        dataset,
        batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        prefetch_factor=2,
        persistent_workers=True,
        drop_last=False,
    ):
        # 采用 BaseDataloader 的构造风格，但保存额外参数
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.prefetch_factor = prefetch_factor
        self.persistent_workers = persistent_workers and num_workers > 0
        self.drop_last = drop_last

        # 构建内部 DataLoader
        self.data_loader = self._create_data_loader()

    def _collate_fn(self, batch):
        images, targets = zip(*batch)

        # 图像填充
        max_h = max(img.shape[1] for img in images)
        max_w = max(img.shape[2] for img in images)
        bsz = len(images)
        c = images[0].shape[0]

        device = images[0].device
        dtype = images[0].dtype
        padded_images = torch.zeros((bsz, c, max_h, max_w), dtype=dtype, device=device)
        for i, img in enumerate(images):
            _, h, w = img.shape
            padded_images[i, :, :h, :w] = img

        # targets 填充
        max_num_gt = 0
        for t in targets:
            boxes = t.get('boxes')
            if boxes is None:
                continue
            num = int(boxes.shape[0]) if hasattr(boxes, 'shape') else len(boxes)
            if num > max_num_gt:
                max_num_gt = num

        if max_num_gt == 0:
            padded_targets = torch.full((bsz, 1, 5), -1.0, dtype=torch.float32, device=device)
        else:
            padded_targets = torch.full((bsz, max_num_gt, 5), -1.0, dtype=torch.float32, device=device)
            for i, t in enumerate(targets):
                boxes = t.get('boxes')
                labels = t.get('labels')
                if boxes is None or (hasattr(boxes, 'shape') and boxes.shape[0] == 0):
                    continue
                boxes_t = boxes if isinstance(boxes, torch.Tensor) else torch.tensor(boxes, dtype=torch.float32)
                labels_t = labels if isinstance(labels, torch.Tensor) else torch.tensor(labels, dtype=torch.float32)

                n = boxes_t.shape[0]
                padded_targets[i, :n, 0] = labels_t.float()
                padded_targets[i, :n, 1:5] = boxes_t.float()

        return padded_images, padded_targets

    def _create_data_loader(self):
        kwargs = dict(
            batch_size=self.batch_size,
            shuffle=self.shuffle,
            num_workers=self.num_workers,
            collate_fn=self._collate_fn,
            pin_memory=self.pin_memory,
            drop_last=self.drop_last,
        )
        if self.num_workers > 0:
            kwargs['prefetch_factor'] = self.prefetch_factor
            kwargs['persistent_workers'] = self.persistent_workers

        return DataLoader(self.dataset, **kwargs)

    def __iter__(self):
        return iter(self.data_loader)

    def __len__(self):
        return len(self.data_loader)