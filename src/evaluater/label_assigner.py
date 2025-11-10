import torch
import torch.nn.functional as F
from abc import ABC, abstractmethod
from src.utils.boxes import bboxes_iou

class LabelAssigner(ABC):
    """标签分配器的抽象基类。"""

    @abstractmethod
    @torch.no_grad()
    def assign(self, priors, strides, pred_bboxes, pred_cls, gt_bboxes_batch, gt_classes_batch):
        """
        为一批图像分配标签。

        Args:
            priors (Tensor): 所有尺度的先验点坐标, shape [N, 2]。
            strides (Tensor): 每个先验点对应的步幅, shape [N, 1]。
            pred_bboxes (Tensor): 批量的预测边界框, shape [B, N, 4]。
            pred_cls (Tensor): 批量的预测类别分数, shape [B, N, C]。
            gt_bboxes_batch (List[Tensor]): 每张图的真实边界框列表。
            gt_classes_batch (List[Tensor]): 每张图的真实类别列表。

        Returns:
            Tuple[Tensor, Tensor, Tensor]:
                - fg_mask (Tensor): 前景掩码, shape [B, N], bool。
                - matched_gt_classes (Tensor): 匹配上的GT类别, shape [num_fg], long。
                - matched_gt_bboxes (Tensor): 匹配上的GT边界框, shape [num_fg, 4]。
        """
        raise NotImplementedError


class SimOTAAssigner(LabelAssigner):
    """
    YOLOX中使用的SimOTA标签分配策略。
    """
    def __init__(self, num_classes, center_radius=2.5, cost_class_weight=1.0, cost_iou_weight=3.0, iou_gamma: float = 1.0):
        super().__init__()
        self.num_classes = num_classes
        self.center_radius = center_radius
        self.cost_class_weight = cost_class_weight
        self.cost_iou_weight = cost_iou_weight
        # 当 iou_gamma < 1.0 相当于对 IoU 做开根后再取 -log（等价于缩放 -log(iou)），用于缓解过强的 IoU 代价
        self.iou_gamma = float(iou_gamma)

    @torch.no_grad()
    def assign(self, priors, strides, pred_bboxes, pred_cls, gt_bboxes_batch, gt_classes_batch):
        bs = pred_bboxes.shape[0]
        device = priors.device

        # 初始化输出
        final_fg_mask = torch.zeros((bs, priors.shape[0]), dtype=torch.bool, device=device)
        final_matched_gt_classes = []
        final_matched_gt_bboxes = []

        for b in range(bs):
            gt_bboxes = gt_bboxes_batch[b]
            gt_classes = gt_classes_batch[b]
            num_gt = len(gt_bboxes)

            if num_gt == 0:
                continue

            # --- 步骤 1: 初步筛选候选区域 ---
            candidate_mask = self._get_candidate_mask(priors, strides, gt_bboxes)
            num_candidates = candidate_mask.sum()
            if num_candidates == 0:
                continue
            
            # 提取候选预测
            candidate_preds_bbox = pred_bboxes[b, candidate_mask]
            candidate_preds_cls = pred_cls[b, candidate_mask]

            # --- 步骤 2: 计算 Cost 矩阵 ---
            pair_wise_ious = bboxes_iou(gt_bboxes, candidate_preds_bbox, xywh=True)
            # IoU 代价，支持对 IoU 做幂变换（iou_gamma<1 即开根）
            if self.iou_gamma != 1.0:
                pair_wise_ious_eff = torch.clamp(pair_wise_ious, 1e-8, 1.0) ** self.iou_gamma
                iou_cost = -torch.log(pair_wise_ious_eff)
            else:
                iou_cost = -torch.log(pair_wise_ious + 1e-8)

            # cls_preds_sigmoid = torch.sigmoid(candidate_preds_cls) # 不再需要提前 sigmoid
            gt_classes = gt_classes.to(candidate_preds_cls.device).long()
            
            # 健壮性处理：确保类别ID在有效范围内
            valid_class_mask = (gt_classes >= 0) & (gt_classes < self.num_classes)
            if not valid_class_mask.all():
                # 如果有无效类别，只在有效类别上计算cost
                gt_bboxes = gt_bboxes[valid_class_mask]
                gt_classes = gt_classes[valid_class_mask]
                pair_wise_ious = pair_wise_ious[valid_class_mask]
                iou_cost = iou_cost[valid_class_mask]
                num_gt = len(gt_bboxes)
                if num_gt == 0:
                    continue

            gt_classes_onehot = F.one_hot(gt_classes, self.num_classes).float()

            # 使用 BCEWithLogitsLoss 以提高数值稳定性并与 AMP 兼容
            cls_cost = F.binary_cross_entropy_with_logits(
                candidate_preds_cls.unsqueeze(0).repeat(num_gt, 1, 1),
                gt_classes_onehot.unsqueeze(1).repeat(1, num_candidates, 1),
                reduction="none"
            ).sum(-1)

            # --- 步骤 3: 动态 K 匹配 ---
            cost_matrix = (
                self.cost_class_weight * cls_cost
                + self.cost_iou_weight * iou_cost
            )
            
            matching_matrix = self._dynamic_k_matching(cost_matrix, pair_wise_ious)

            # --- 步骤 4: 提取分配结果 ---
            is_matched_for_any_gt = matching_matrix.sum(0) > 0
            matched_candidate_indices_in_cand = torch.where(is_matched_for_any_gt)[0]
            
            if matched_candidate_indices_in_cand.numel() == 0:
                continue

            matched_gt_indices = matching_matrix[:, matched_candidate_indices_in_cand].argmax(0)

            global_indices = torch.where(candidate_mask)[0]
            final_fg_mask[b, global_indices[matched_candidate_indices_in_cand]] = True
            
            final_matched_gt_classes.append(gt_classes[matched_gt_indices])
            final_matched_gt_bboxes.append(gt_bboxes[matched_gt_indices])

        return (
            final_fg_mask,
            torch.cat(final_matched_gt_classes) if final_matched_gt_classes else torch.tensor([], device=device, dtype=torch.long),
            torch.cat(final_matched_gt_bboxes) if final_matched_gt_bboxes else torch.zeros((0, 4), device=device, dtype=torch.float),
        )

    def _get_candidate_mask(self, priors, strides, gt_bboxes):
        num_gt = gt_bboxes.shape[0]
        
        # 将先验网格从 cell 坐标转换到像素坐标，确保与 gt_bboxes(像素单位) 一致
        # priors: [N,2] (grid_x, grid_y), strides: [N,1]
        priors_in_pixels = priors * strides  # 广播到 [N,2]
        priors_ = priors_in_pixels.unsqueeze(0)
        gt_bboxes_ = gt_bboxes.unsqueeze(1)

        gt_tl = gt_bboxes_[..., :2] - gt_bboxes_[..., 2:] / 2
        gt_br = gt_bboxes_[..., :2] + gt_bboxes_[..., 2:] / 2
        is_in_box = (priors_ > gt_tl).all(-1) & (priors_ < gt_br).all(-1)
        is_in_box_any = is_in_box.any(0)

        gt_centers = gt_bboxes[..., :2]
        radius = self.center_radius * strides.squeeze(-1)  # 半径转为像素尺度
        center_dists = torch.cdist(priors_in_pixels, gt_centers)
        is_in_center = (center_dists < radius.unsqueeze(-1)).any(1)

        return is_in_box_any | is_in_center

    def _dynamic_k_matching(self, cost, pair_wise_ious):
        num_gt, num_candidates = cost.shape
        matching_matrix = torch.zeros_like(cost)

        n_candidate_k = min(10, num_candidates)
        topk_ious, _ = torch.topk(pair_wise_ious, n_candidate_k, dim=1)
        dynamic_k = torch.clamp(topk_ious.sum(1).int(), min=1)

        for gt_idx in range(num_gt):
            k = min(dynamic_k[gt_idx].item(), num_candidates)
            _, pos_idx = torch.topk(cost[gt_idx], k=k, largest=False)
            matching_matrix[gt_idx, pos_idx] = 1.0

        is_assigned_to_multiple = matching_matrix.sum(0) > 1
        if is_assigned_to_multiple.any():
            conflicting_indices = torch.where(is_assigned_to_multiple)[0]
            
            for cand_idx in conflicting_indices:
                cost_for_this_cand = cost[:, cand_idx]
                is_assigned_for_this_cand = matching_matrix[:, cand_idx].bool()
                
                cost_for_this_cand[~is_assigned_for_this_cand] = 100000.0
                min_cost_gt_idx = cost_for_this_cand.argmin()
                
                matching_matrix[:, cand_idx] = 0.0
                matching_matrix[min_cost_gt_idx, cand_idx] = 1.0
        
        return matching_matrix
