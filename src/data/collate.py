import torch
from typing import List, Tuple, Dict, Any


def padded_collate(batch: List[Tuple[torch.Tensor, Dict[str, Any]]]):
    """
    将变长标注的样本进行对齐填充，返回:
    - images: Tensor[B, C, max_H, max_W]
    - targets: Tensor[B, max_gt, 5]，格式为 (cls, cx, cy, w, h)，用 -1 填充空位

    约定:
    - 输入 batch 中的每个元素为 (image, target)；
      image 为 Tensor[C, H, W]；
      target 为 dict，包含:
        - 'boxes': Tensor[N, 4]，默认为 cxcywh 格式（由数据增强流程控制）
        - 'labels': Tensor[N]
    """
    if not batch:
        return torch.empty(0), torch.empty(0)

    images, targets = zip(*batch)

    # 1) 图像尺寸填充到批次内最大 H/W
    max_h = max(int(img.shape[1]) for img in images)
    max_w = max(int(img.shape[2]) for img in images)
    bsz = len(images)
    c = int(images[0].shape[0])

    dtype = images[0].dtype
    padded_images = torch.zeros((bsz, c, max_h, max_w), dtype=dtype)
    for i, img in enumerate(images):
        _, h, w = img.shape
        padded_images[i, :, :h, :w] = img

    # 2) 目标框填充到批次内最大 GT 数
    max_num_gt = 0
    for t in targets:
        boxes = t.get('boxes', None)
        num = int(boxes.shape[0]) if isinstance(boxes, torch.Tensor) else (len(boxes) if boxes is not None else 0)
        if num > max_num_gt:
            max_num_gt = num

    if max_num_gt == 0:
        # 至少保留一个位置，全部为 -1，避免下游 shape 为空
        padded_targets = torch.full((bsz, 1, 5), -1.0, dtype=torch.float32)
    else:
        padded_targets = torch.full((bsz, max_num_gt, 5), -1.0, dtype=torch.float32)
        for i, t in enumerate(targets):
            boxes = t.get('boxes', None)
            labels = t.get('labels', None)
            if boxes is None or (isinstance(boxes, torch.Tensor) and boxes.numel() == 0):
                continue
            boxes_t = boxes if isinstance(boxes, torch.Tensor) else torch.tensor(boxes, dtype=torch.float32)
            labels_t = labels if isinstance(labels, torch.Tensor) else torch.tensor(labels, dtype=torch.float32)

            n = int(boxes_t.shape[0])
            padded_targets[i, :n, 0] = labels_t.to(torch.float32)
            padded_targets[i, :n, 1:5] = boxes_t.to(torch.float32)

    return padded_images, padded_targets
