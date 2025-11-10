"""
该模块提供了用于计算目标检测平均精度均值 (mAP) 的完整实现。
"""
import torch
from typing import List, Dict, Tuple, Union
from collections import defaultdict
from ..utils.boxes import bboxes_iou # 1. 导入 bboxes_iou

class MeanAveragePrecision:
    """
    一个用于计算 mAP 的状态类。
    """
    def __init__(self, num_classes: int, iou_thresholds: Tuple[float, ...] = (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)):
        """
        初始化 mAP 计算器。
        Args:
            num_classes (int): 数据集中的类别总数。
            iou_thresholds (Tuple[float, ...]): 用于计算 AP 的 IoU 阈值元组。
        """
        self.num_classes = num_classes
        self.iou_thresholds = iou_thresholds
        self.device = torch.device("cpu") # 计算在CPU上进行以节省显存
        self.reset()

    def update(self, preds: List[Dict[str, torch.Tensor]], targets: List[Dict[str, torch.Tensor]]):
        """
        用一个批次的数据更新内部状态。
        Args:
            preds (List[Dict]): 模型预测结果列表。每个字典包含 'boxes', 'scores', 'labels'。
            targets (List[Dict]): 真实标签列表。每个字典包含 'boxes', 'labels'。
        """
        for i, p in enumerate(preds):
            # 将数据移动到CPU并存储
            self.predictions.append({
                'boxes': p['boxes'].to(self.device),
                'scores': p['scores'].to(self.device),
                'labels': p['labels'].to(self.device),
                'image_idx': torch.full((p['boxes'].shape[0],), i, device=self.device)
            })
        
        for i, t in enumerate(targets):
            self.ground_truths.append({
                'boxes': t['boxes'].to(self.device),
                'labels': t['labels'].to(self.device),
                'image_idx': torch.full((t['boxes'].shape[0],), i, device=self.device)
            })

    def compute(self) -> Dict[str, Union[float, List[float]]]:
        """
        根据累积的所有数据计算 mAP。
        """
        if not self.predictions or not self.ground_truths:
            return {}

        # 1. 按类别整理所有预测和真实框
        preds_by_class, gts_by_class = self._organize_by_class()

        # 2. 计算每个类别在每个IoU阈值下的AP
        aps = torch.zeros((len(self.iou_thresholds), self.num_classes), device=self.device)
        for iou_idx, iou_thresh in enumerate(self.iou_thresholds):
            for class_id in range(self.num_classes):
                ap = self._calculate_ap_for_class(
                    preds_by_class[class_id], 
                    gts_by_class[class_id], 
                    iou_thresh
                )
                aps[iou_idx, class_id] = ap
        
        # 3. 格式化并返回最终结果
        return self._format_results(aps)

    def reset(self):
        """清空内部状态，为下一个评估周期做准备。"""
        self.predictions = []
        self.ground_truths = []

    def _organize_by_class(self) -> Tuple[Dict, Dict]:
        """将数据按类别 ID 重新组织。"""
        preds_by_class = defaultdict(list)
        gts_by_class = defaultdict(list)

        for pred in self.predictions:
            for label in torch.unique(pred['labels']):
                class_preds = pred['boxes'][pred['labels'] == label]
                class_scores = pred['scores'][pred['labels'] == label]
                class_img_idx = pred['image_idx'][pred['labels'] == label]
                preds_by_class[label.item()].append(torch.cat([
                    class_img_idx.unsqueeze(1),
                    class_scores.unsqueeze(1),
                    class_preds
                ], dim=1))

        for gt in self.ground_truths:
            for label in torch.unique(gt['labels']):
                class_gts = gt['boxes'][gt['labels'] == label]
                class_img_idx = gt['image_idx'][gt['labels'] == label]
                gts_by_class[label.item()].append(torch.cat([
                    class_img_idx.unsqueeze(1),
                    class_gts
                ], dim=1))
        
        # 将已存在的类拼接为单一 Tensor
        for class_id in list(preds_by_class.keys()):
            preds_by_class[class_id] = torch.cat(preds_by_class[class_id], dim=0)
        for class_id in list(gts_by_class.keys()):
            gts_by_class[class_id] = torch.cat(gts_by_class[class_id], dim=0)

        # 为所有类别补齐占位（空 Tensor），避免默认 dict 返回 list 导致 AttributeError
        for class_id in range(self.num_classes):
            if class_id not in preds_by_class:
                preds_by_class[class_id] = torch.empty((0, 6), device=self.device)
            else:
                preds_by_class[class_id] = preds_by_class[class_id].to(self.device)

            if class_id not in gts_by_class:
                gts_by_class[class_id] = torch.empty((0, 5), device=self.device)
            else:
                gts_by_class[class_id] = gts_by_class[class_id].to(self.device)

        return preds_by_class, gts_by_class

    def _calculate_ap_for_class(self, preds: torch.Tensor, gts: torch.Tensor, iou_thresh: float) -> float:
        """为单个类别在给定的 IoU 阈值下计算平均精度 (AP)。"""
        if gts.numel() == 0:
            return 0.0 if preds.numel() == 0 else 0.0
        
        if preds.numel() == 0:
            return 0.0

        # 按置信度排序预测
        preds = preds[preds[:, 1].argsort(descending=True)]
        
        num_gts = gts.shape[0]
        num_preds = preds.shape[0]
        
        tp = torch.zeros(num_preds, device=self.device)
        fp = torch.zeros(num_preds, device=self.device)
        
        # 记录每个图像中已被匹配的真实框
        gts_per_image = defaultdict(list)
        for gt in gts:
            gts_per_image[gt[0].item()].append(gt[1:])
        
        detected_gts = {img_idx: torch.zeros(len(boxes), dtype=torch.bool, device=self.device) 
                        for img_idx, boxes in gts_per_image.items()}

        for i in range(num_preds):
            pred_img_idx = preds[i, 0].item()
            pred_box = preds[i, 2:].unsqueeze(0)
            
            if pred_img_idx not in gts_per_image:
                fp[i] = 1
                continue

            gt_boxes = torch.stack(gts_per_image[pred_img_idx])
            # 3. 使用 bboxes_iou
            ious = bboxes_iou(pred_box, gt_boxes).squeeze(0)
            
            best_iou, best_gt_idx = ious.max(0)
            
            if best_iou >= iou_thresh and not detected_gts[pred_img_idx][best_gt_idx]:
                tp[i] = 1
                detected_gts[pred_img_idx][best_gt_idx] = True
            else:
                fp[i] = 1
        
        # 计算 precision 和 recall
        tp_cumsum = torch.cumsum(tp, dim=0)
        fp_cumsum = torch.cumsum(fp, dim=0)
        
        recalls = tp_cumsum / (num_gts + 1e-6)
        precisions = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-6)
        
        # 计算 AP (Area under PR curve)
        precisions = torch.cat([torch.tensor([1.0], device=self.device), precisions])
        recalls = torch.cat([torch.tensor([0.0], device=self.device), recalls])
        
        # 使用trapz计算曲线下面积
        ap = torch.trapz(precisions, recalls)
        
        return ap.item()

    def _format_results(self, aps: torch.Tensor) -> Dict:
        """将计算出的 AP 格式化为最终的输出字典。"""
        results = {}
        
        # mAP over all IoU thresholds
        mAP = aps.mean()
        results['mAP'] = mAP.item()
        
        # AP per class (averaged over all IoU thresholds)
        ap_per_class = aps.mean(dim=0)
        results['AP_per_class'] = ap_per_class.tolist()

        # Specific IoU thresholds
        for i, iou_thresh in enumerate(self.iou_thresholds):
            key = f"mAP@{iou_thresh:.2f}"
            results[key] = aps[i].mean().item()
            
        return results

