import torch
import torch.nn.functional as F
from typing import List, Tuple, Optional

try:
    from torchvision.ops import nms
except Exception:
    nms = None


@torch.no_grad()
def decode_and_nms(
    outputs: List[torch.Tensor],
    score_thresh: float = 0.3,
    nms_thresh: float = 0.45,
    top_k: int = 100,
    strides: Tuple[int, int, int] = (8, 16, 32),
    # 轻量置信度校准：对 logits 做温度缩放，>1.0 会降低极端置信度
    obj_temp: float = 1.0,
    cls_temp: float = 1.0,
    # 可选：score 调和指数，score = (obj^alpha) * (cls^(1-alpha))
    score_alpha: float = 0.5,
    # 是否使用类无关 NMS（可消除“同位置不同类别”的重复框）
    class_agnostic: bool = False,
    # 过滤极小框（像素面积），默认不过滤
    min_box_area: float = 0.0,
) -> List[torch.Tensor]:
    """
    将 YOLO 头的多尺度输出解码并做 NMS。

    Args:
        outputs: List[Tensor]，每个张量形状为 [B, 5+C, H, W]，顺序与 strides 对应。
        score_thresh: 置信度阈值 (obj * cls)
        nms_thresh: NMS IoU 阈值
        top_k: 每张图像最多保留的框数量
        strides: 各尺度步幅，与 outputs 对应

    Returns:
        List[Tensor]: 每张图像的预测，张量形状 [N, 6]，列为 [x1, y1, x2, y2, score, class_id]
        坐标基于当前网络输入空间（如 letterbox 后的尺寸）。
    """
    device = outputs[0].device
    B = outputs[0].shape[0]

    # 预解码所有尺度
    decoded = []  # 每尺度: (boxes_xyxy[B, HW, 4], obj[B, HW, 1], cls[B, HW, C])
    for feat, stride in zip(outputs, strides):
        B_, C_, H, W = feat.shape
        assert B_ == B

        # [B, 5+C, H, W] -> [B, H, W, 5+C]
        pred = feat.permute(0, 2, 3, 1).contiguous()
        reg = pred[..., :4]
        obj = pred[..., 4:5]
        cls = pred[..., 5:]

        # 网格
        gy, gx = torch.meshgrid(
            torch.arange(H, device=device, dtype=reg.dtype),
            torch.arange(W, device=device, dtype=reg.dtype),
            indexing='ij'
        )
        grid = torch.stack((gx, gy), dim=-1).view(1, H, W, 2)  # [1,H,W,2]

        # 解码到像素坐标 (cx,cy,w,h)
        cxcy = (grid + reg[..., :2]) * float(stride)
        wh = torch.exp(reg[..., 2:]) * float(stride)

        # 转 xyxy
        x1y1 = cxcy - wh / 2.0
        x2y2 = cxcy + wh / 2.0
        boxes_xyxy = torch.cat((x1y1, x2y2), dim=-1).view(B, -1, 4)

        decoded.append((boxes_xyxy, obj.view(B, -1, 1), cls.view(B, -1, cls.shape[-1])))

    # 汇总所有尺度
    per_image_preds = []
    for b in range(B):
        boxes_all = []
        scores_all = []
        labels_all = []

        for boxes_xyxy, obj, cls in decoded:
            boxes_b = boxes_xyxy[b]  # [N,4]
            # 温度缩放（抑制过高置信度的误检），保持兼容：默认 temp=1 不改变
            obj_b = torch.sigmoid(obj[b] / max(1e-6, obj_temp))  # [N,1]
            cls_b = torch.sigmoid(cls[b] / max(1e-6, cls_temp))  # [N,C]
            # 调和融合：obj^alpha * cls^(1-alpha)
            if score_alpha is not None:
                alpha = float(score_alpha)
                alpha = min(max(alpha, 0.0), 1.0)
                scores_b = (obj_b.clamp_min(1e-6) ** alpha) * (cls_b.clamp_min(1e-6) ** (1.0 - alpha))
            else:
                scores_b = (obj_b * cls_b)

            # 展平成一维候选（先用 argmax 方案；随后再做 per-class NMS）
            scores_max, labels = scores_b.max(dim=1)  # [N], [N]
            keep = scores_max >= score_thresh
            boxes_all.append(boxes_b[keep])
            scores_all.append(scores_max[keep])
            labels_all.append(labels[keep])

        if len(boxes_all) == 0:
            per_image_preds.append(torch.empty((0, 6), device=device))
            continue

        boxes_cat = torch.cat(boxes_all, dim=0)
        scores_cat = torch.cat(scores_all, dim=0)
        labels_cat = torch.cat(labels_all, dim=0)

        # 按 NMS 模式做抑制
        keep_boxes = []
        keep_scores = []
        keep_labels = []

        if nms is None:
            # 如果没有 torchvision.ops.nms，则直接取 top_k 作为退化方案
            topk = min(top_k, boxes_cat.shape[0])
            top_idx = torch.topk(scores_cat, k=topk, dim=0).indices
            boxes_kept = boxes_cat[top_idx]
            scores_kept = scores_cat[top_idx]
            labels_kept = labels_cat[top_idx]
        else:
            # 可选：过滤极小框（面积）
            if min_box_area > 0.0:
                wh = (boxes_cat[:, 2:4] - boxes_cat[:, 0:2]).clamp(min=0)
                area = (wh[:, 0] * wh[:, 1])
                area_mask = area >= float(min_box_area)
                boxes_cat = boxes_cat[area_mask]
                scores_cat = scores_cat[area_mask]
                labels_cat = labels_cat[area_mask]

            if boxes_cat.numel() == 0:
                per_image_preds.append(torch.empty((0, 6), device=device))
                continue

            if class_agnostic:
                # 类无关 NMS：直接对所有候选一起做 NMS
                keep_idx = nms(boxes_cat, scores_cat, nms_thresh)
                boxes_kept = boxes_cat[keep_idx]
                scores_kept = scores_cat[keep_idx]
                labels_kept = labels_cat[keep_idx]
            else:
                # 按类别分别做 NMS，最后合并
                for c in labels_cat.unique():
                    cls_mask = labels_cat == c
                    boxes_c = boxes_cat[cls_mask]
                    scores_c = scores_cat[cls_mask]
                    if boxes_c.numel() == 0:
                        continue
                    keep_idx = nms(boxes_c, scores_c, nms_thresh)
                    keep_boxes.append(boxes_c[keep_idx])
                    keep_scores.append(scores_c[keep_idx])
                    keep_labels.append(labels_cat[cls_mask][keep_idx])

                if len(keep_boxes) == 0:
                    per_image_preds.append(torch.empty((0, 6), device=device))
                    continue

                boxes_kept = torch.cat(keep_boxes, dim=0)
                scores_kept = torch.cat(keep_scores, dim=0)
                labels_kept = torch.cat(keep_labels, dim=0)

            # 取 top_k
            if boxes_kept.shape[0] > top_k:
                top_idx = torch.topk(scores_kept, k=top_k, dim=0).indices
                boxes_kept = boxes_kept[top_idx]
                scores_kept = scores_kept[top_idx]
                labels_kept = labels_kept[top_idx]

        preds = torch.cat(
            [boxes_kept, scores_kept.unsqueeze(1), labels_kept.float().unsqueeze(1)], dim=1
        )  # [N,6]
        per_image_preds.append(preds)

    return per_image_preds
import torch
import torchvision

class PostProcessor:
    def __init__(self, conf_thresh=0.25, nms_thresh=0.45):
        self.conf_thresh = conf_thresh
        self.nms_thresh = nms_thresh

    def __call__(self, preds, priors, strides):
        """
        对模型原始输出进行后处理。
        :param preds: list of Tensors, 来自YOLOHeads的原始输出, 每个元素形状为 [B, C, H, W]
        :param priors: Tensor, 形状为 [N, 2], 所有网格的(x,y)坐标
        :param strides: Tensor, 形状为 [N, 1], 每个网格的步幅
        :return: list of Tensors, 每个Tensor包含一张图片的最终检测结果 [x1, y1, x2, y2, score, class_id]
        """
        # 1. 展平与拼接
        all_preds = []
        for p in preds:
            B, _, H, W = p.shape
            p = p.permute(0, 2, 3, 1).reshape(B, -1, p.shape[1])
            all_preds.append(p)
        total_pred = torch.cat(all_preds, dim=1) # [B, N, 4+1+num_classes]

        # 2. 解码与激活
        reg_preds_flat = total_pred[..., :4]  # [B, N, 4]
        obj_preds_flat = total_pred[..., 4:5]  # [B, N, 1]
        cls_preds_flat = total_pred[..., 5:]   # [B, N, num_classes]

        # 解码边界框 (cx, cy, w, h) -> (x1, y1, x2, y2)
        # priors: [N, 2], strides: [N, 1]
        # 需要添加 batch 维度以匹配 reg_preds_flat: [B, N, 4]
        priors_expand = priors.unsqueeze(0)  # [1, N, 2]
        strides_expand = strides.unsqueeze(0)  # [1, N, 1]
        
        # 解码中心点坐标和宽高
        box_cx = (priors_expand[..., 0:1] + reg_preds_flat[..., 0:1]) * strides_expand
        box_cy = (priors_expand[..., 1:2] + reg_preds_flat[..., 1:2]) * strides_expand
        box_w = torch.exp(reg_preds_flat[..., 2:3]) * strides_expand
        box_h = torch.exp(reg_preds_flat[..., 3:4]) * strides_expand
        
        # 从中心点格式 (cx, cy, w, h) 转换为角点格式 (x1, y1, x2, y2)
        decoded_boxes = torch.cat([
            box_cx - box_w / 2,  # x1
            box_cy - box_h / 2,  # y1
            box_cx + box_w / 2,  # x2
            box_cy + box_h / 2   # y2
        ], dim=-1)  # [B, N, 4]

        # 应用 sigmoid
        obj_conf = torch.sigmoid(obj_preds_flat)
        cls_conf = torch.sigmoid(cls_preds_flat)
        
        # 裁剪边界框坐标到非负值（在图像尺寸范围内）
        # 注意：这里我们只裁剪到 >= 0，具体的图像尺寸裁剪应该在调用者处理
        decoded_boxes = torch.clamp(decoded_boxes, min=0.0)

        # 3. 阈值过滤与NMS
        final_scores = obj_conf * cls_conf
        max_scores, max_classes = torch.max(final_scores, dim=-1)
        
        output = [None] * total_pred.shape[0]
        for i in range(total_pred.shape[0]): # 遍历批次中的每张图片
            keep_mask = max_scores[i] > self.conf_thresh
            
            boxes_to_nms = decoded_boxes[i][keep_mask]
            scores_to_nms = max_scores[i][keep_mask]
            classes_to_nms = max_classes[i][keep_mask]

            if boxes_to_nms.shape[0] == 0:
                continue

            nms_indices = torchvision.ops.nms(boxes_to_nms, scores_to_nms, self.nms_thresh)
            
            final_boxes = boxes_to_nms[nms_indices]
            final_scores = scores_to_nms[nms_indices]
            final_classes = classes_to_nms[nms_indices]

            output[i] = torch.cat([
                final_boxes, 
                final_scores.unsqueeze(1), 
                final_classes.unsqueeze(1).float()
            ], dim=1)
            
        return output
