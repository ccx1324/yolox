import torch
import numpy as np

def xywh_to_xyxy(boxes):
    """
    将边界框格式从 COCO 风格的 [x, y, w, h] (左上角 + 宽高)
    转换为 [x1, y1, x2, y2] (左上和右下坐标)。

    支持输入为一维或二维张量；若输入为空，直接返回。
    """
    if boxes.numel() == 0:
        return boxes

    squeeze = False
    if boxes.dim() == 1:
        boxes = boxes.unsqueeze(0)
        squeeze = True

    x, y, w, h = boxes.unbind(-1)
    x1 = x
    y1 = y
    x2 = x + w
    y2 = y + h
    out = torch.stack((x1, y1, x2, y2), dim=-1)
    return out.squeeze(0) if squeeze else out

def bboxes_iou(boxes1, boxes2, xywh=False, iou_type="iou"):
    """
    计算两组边界框之间的交并比 (IoU)，支持多种IoU类型。

    Args:
        boxes1 (torch.Tensor): 第一组边界框，形状为 [N, 4]。
        boxes2 (torch.Tensor): 第二组边界框，形状为 [M, 4]。
        xywh (bool): 输入的边界框格式是否为 (cx, cy, w, h)。
                     默认为 False，表示输入为 (x1, y1, x2, y2)。
        iou_type (str): 计算的IoU类型，可选值为 "iou", "giou", "diou", "ciou"。
                        默认为 "iou"。

    Returns:
        torch.Tensor: IoU值，形状为 [N, M]。
                      注意：返回的是IoU值本身，而不是损失 (1-IoU)。
    """
    # 1. 统一坐标格式为 (x1, y1, x2, y2)
    if xywh:
        boxes1 = _xywh_to_xyxy(boxes1)
        boxes2 = _xywh_to_xyxy(boxes2)

    # 确保 boxes1 和 boxes2 至少是二维的
    if boxes1.dim() == 1:
        boxes1 = boxes1.unsqueeze(0)
    if boxes2.dim() == 1:
        boxes2 = boxes2.unsqueeze(0)

    # 扩展维度以进行广播计算: [N, 1, 4] 和 [1, M, 4]
    b1 = boxes1.unsqueeze(1)
    b2 = boxes2.unsqueeze(0)

    # 2. 计算标准 IoU
    inter_x1 = torch.max(b1[..., 0], b2[..., 0])
    inter_y1 = torch.max(b1[..., 1], b2[..., 1])
    inter_x2 = torch.min(b1[..., 2], b2[..., 2])
    inter_y2 = torch.min(b1[..., 3], b2[..., 3])

    inter_w = torch.clamp(inter_x2 - inter_x1, min=0)
    inter_h = torch.clamp(inter_y2 - inter_y1, min=0)
    inter_area = inter_w * inter_h

    area1 = (b1[..., 2] - b1[..., 0]) * (b1[..., 3] - b1[..., 1])
    area2 = (b2[..., 2] - b2[..., 0]) * (b2[..., 3] - b2[..., 1])
    union_area = area1 + area2 - inter_area

    iou = inter_area / (union_area + 1e-7)

    if iou_type == "iou":
        return iou

    # 3. 计算 GIoU, DIoU, CIoU 所需的附加项
    # 最小闭包框
    closure_x1 = torch.min(b1[..., 0], b2[..., 0])
    closure_y1 = torch.min(b1[..., 1], b2[..., 1])
    closure_x2 = torch.max(b1[..., 2], b2[..., 2])
    closure_y2 = torch.max(b1[..., 3], b2[..., 3])
    closure_area = (closure_x2 - closure_x1) * (closure_y2 - closure_y1)

    if iou_type == "giou":
        giou = iou - (closure_area - union_area) / (closure_area + 1e-7)
        return giou

    # 中心点距离
    b1_cx = (b1[..., 0] + b1[..., 2]) / 2
    b1_cy = (b1[..., 1] + b1[..., 3]) / 2
    b2_cx = (b2[..., 0] + b2[..., 2]) / 2
    b2_cy = (b2[..., 1] + b2[..., 3]) / 2
    center_dist_sq = (b1_cx - b2_cx)**2 + (b1_cy - b2_cy)**2

    # 闭包框对角线距离
    closure_diag_sq = (closure_x2 - closure_x1)**2 + (closure_y2 - closure_y1)**2 + 1e-7

    diou = iou - center_dist_sq / closure_diag_sq
    if iou_type == "diou":
        return diou

    # 长宽比一致性
    b1_w = b1[..., 2] - b1[..., 0]
    b1_h = b1[..., 3] - b1[..., 1]
    b2_w = b2[..., 2] - b2[..., 0]
    b2_h = b2[..., 3] - b2[..., 1]
    
    v = (4 / (np.pi**2)) * torch.pow(torch.atan(b2_w / (b2_h + 1e-7)) - torch.atan(b1_w / (b1_h + 1e-7)), 2)
    
    with torch.no_grad():
        alpha = v / (1 - iou + v + 1e-7)
        
    ciou = diou - alpha * v
    if iou_type == "ciou":
        return ciou

    raise ValueError(f"不支持的 iou_type: {iou_type}")


def _xywh_to_xyxy(boxes):
    """
    内部辅助函数，将边界框格式从 [cx, cy, w, h] 转换为 [x1, y1, x2, y2]。
    """
    if boxes.numel() == 0:
        return boxes
    
    cx, cy, w, h = boxes.T
    x1 = cx - w / 2
    y1 = cy - h / 2
    x2 = cx + w / 2
    y2 = cy + h / 2
    return torch.stack((x1, y1, x2, y2), dim=-1)

def xyxy_to_cxcywh(boxes):
    """
    将边界框格式从 [x1, y1, x2, y2] 转换为 [cx, cy, w, h]。
    """
    if boxes.numel() == 0:
        return boxes
        
    x1, y1, x2, y2 = boxes.T
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    w = x2 - x1
    h = y2 - y1
    return torch.stack((cx, cy, w, h), dim=-1)