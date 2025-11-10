import torch
import torch.nn as nn
import torch.nn.functional as F
from src.utils.boxes import bboxes_iou
from .label_assigner import SimOTAAssigner

class YOLOXLoss(nn.Module):
    """
    YOLOX Loss, 整合了 SimOTA 标签分配和三种损失的计算。
    这个类被设计为与一个输出单一解码后张量 [B, N, 5+C] 的模型头协同工作。
    """
    def __init__(self, num_classes, strides=[8, 16, 32], label_assigner=None,
                 iou_type: str = 'giou', iou_power: float = 1.0,
                 reg_weight: float = 5.0, l1_wh_weight: float = 0.0,
                 l1_enable_after_steps: int = 0,
                 # 分类项可选使用 Sigmoid Focal Loss
                 use_focal: bool = False, focal_alpha: float = 0.25, focal_gamma: float = 2.0,
                 # 标签平滑（分类 one-hot）
                 label_smoothing: float = 0.0,
                 # Objectness 负样本权重（抑制海量负样本的规模效应）
                 neg_obj_weight: float = 0.5):
        super().__init__()
        self.num_classes = num_classes
        self.strides = tuple(strides) # 使用元组以支持哈希
        # IoU 配置：默认使用 GIoU，支持将 IoU 提升至指定幂（例如开根 iou_power=0.5）
        # 注意：当使用 GIoU 时不建议对其做开根，若需要开根建议切换 iou_type='iou'
        self.iou_type = iou_type
        self.iou_power = float(iou_power)
        # 回归项与附加 wh-L1 项权重
        self.reg_weight = float(reg_weight)
        self.l1_wh_weight = float(l1_wh_weight)
        # L1 门控（仅在达到指定全局 step 后启用）；0 表示不延迟
        self.l1_enable_after_steps = int(l1_enable_after_steps)
        self._global_step = 0

        # 分类损失配置
        self.use_focal = bool(use_focal)
        self.focal_alpha = float(focal_alpha)
        self.focal_gamma = float(focal_gamma)
        self.cls_smoothing = float(label_smoothing)
        # Objectness 负样本权重
        self.neg_obj_weight = float(neg_obj_weight)

        # 标签分配器
        if label_assigner is None:
            # 保持向后兼容，如果未提供，则使用默认的SimOTAAssigner
            self.label_assigner = SimOTAAssigner(num_classes=num_classes)
        else:
            self.label_assigner = label_assigner

        # 损失函数
        self.bce_loss = nn.BCEWithLogitsLoss(reduction="none")
        
        # 定义损失名称，以便调度器可以识别
        self.loss_names = ["loss_cls", "loss_iou", "loss_obj"]
        
        # 缓存，避免重复计算先验
        self.priors_cache = {}

    def forward(self, preds_list, targets):
        """
        计算总损失。
        Args:
            preds_list (List[Tensor]): 模型输出的特征图列表, 每个元素 shape [B, 5+C, H, W]。
            targets (Tensor): 真实标签, shape [B, max_gt, 5], (cls, cx, cy, w, h)。
                              如果一张图片没有足够的GT，会用-1填充。
        """
        # 1) 解码并展平预测
        preds, priors, expanded_strides = self._decode_and_flatten_preds(preds_list)
        bs, num_priors, _ = preds.shape
        device = preds.device

        # 2) 拆分模型预测
        pred_bboxes = preds[..., :4]    # [B, N, 4]
        pred_obj = preds[..., 4:5]      # [B, N, 1]
        pred_cls = preds[..., 5:]       # [B, N, C]

        # 3) 准备真实标签
        gt_bboxes_batch = []
        gt_classes_batch = []
        for i in range(bs):
            valid_mask = targets[i, :, 0] != -1
            gt_bboxes_batch.append(targets[i, valid_mask, 1:])
            gt_classes_batch.append(targets[i, valid_mask, 0].long())

        # 4) 标签分配
        fg_mask, matched_gt_classes, matched_gt_bboxes = self.label_assigner.assign(
            priors, expanded_strides, pred_bboxes, pred_cls, gt_bboxes_batch, gt_classes_batch
        )
        num_fg = fg_mask.sum()

        # 5) 计算各项损失
        # 5.1 分类与回归（仅对前景）——先算回归以便用 IoU 作为 obj 的质量引导
        if num_fg > 0:
            pred_cls_fg = pred_cls[fg_mask]                    # [num_fg, C]
            clamped_gt = torch.clamp(matched_gt_classes, 0, self.num_classes - 1)
            target_cls_onehot = F.one_hot(clamped_gt, self.num_classes).float()  # [num_fg, C]
            # 标签平滑
            eps = self.cls_smoothing
            if eps > 0.0:
                target_cls_onehot = (1 - eps) * target_cls_onehot + eps / self.num_classes
            # 分类损失：可选 Focal，否则 BCE
            if self.use_focal:
                # Sigmoid Focal Loss（对 logits 计算）
                # 参考 RetinaNet 实现：
                # CE = BCEWithLogits(logits, target)
                # p = sigmoid(logits)
                # p_t = p*target + (1-p)*(1-target)
                # alpha_t = alpha*target + (1-alpha)*(1-target)
                # loss = alpha_t * (1-p_t)^gamma * CE
                with torch.no_grad():
                    p = torch.sigmoid(pred_cls_fg)
                    p_t = p * target_cls_onehot + (1.0 - p) * (1.0 - target_cls_onehot)
                    alpha_t = self.focal_alpha * target_cls_onehot + (1.0 - self.focal_alpha) * (1.0 - target_cls_onehot)
                    modulating = (1.0 - p_t).clamp(min=0.0, max=1.0) ** self.focal_gamma
                ce = self.bce_loss(pred_cls_fg, target_cls_onehot)
                focal = alpha_t * modulating * ce
                loss_cls = focal.mean(dim=-1).sum()
            else:
                # 为了数值稳定与尺度一致性，先在类别维上取均值，再在样本上求和
                bce_per_cls = self.bce_loss(pred_cls_fg, target_cls_onehot)  # [num_fg, C]
                loss_cls = bce_per_cls.mean(dim=-1).sum()                    # 标准化类别维度影响

            pred_bboxes_fg = pred_bboxes[fg_mask]
            # IoU 计算（支持 iou/giou/diou/ciou）与可选开根
            iou_type_l = self.iou_type.lower()
            if iou_type_l in ('giou', 'diou', 'ciou'):
                # 计算成对（一一对应）的 IoU（取对角线），避免 O(N^2) 的两两组合
                iou_mat = bboxes_iou(pred_bboxes_fg, matched_gt_bboxes, xywh=True, iou_type=iou_type_l)
                # 对角即每个预测与其匹配 GT 的 IoU
                iou_vec = torch.diag(iou_mat)
                loss_iou = (1 - iou_vec).sum()
            else:  # 'iou'
                # 使用标准 IoU，并按需要做幂变换（例如 iou_power=0.5 表示开根）
                iou_mat = bboxes_iou(pred_bboxes_fg, matched_gt_bboxes, xywh=True, iou_type='iou')
                iou_vec = torch.diag(iou_mat)
                iou_eff = torch.clamp(iou_vec, 0.0, 1.0)
                if self.iou_power != 1.0:
                    iou_eff = torch.pow(iou_eff + 1e-8, self.iou_power)
                loss_iou = (1 - iou_eff).sum()

            # 可选：对宽高加入对数域 L1，缓解“小框不长大”的问题
            loss_l1_wh = torch.tensor(0.0, device=device)
            if self.l1_wh_weight > 0.0:
                eps = 1e-6
                pw = torch.log(pred_bboxes_fg[:, 2] + eps)
                ph = torch.log(pred_bboxes_fg[:, 3] + eps)
                gw = torch.log(matched_gt_bboxes[:, 2] + eps)
                gh = torch.log(matched_gt_bboxes[:, 3] + eps)
                loss_l1_wh = (pw - gw).abs().sum() + (ph - gh).abs().sum()
        else:
            loss_cls = torch.tensor(0.0, device=device)
            loss_iou = torch.tensor(0.0, device=device)
            loss_l1_wh = torch.tensor(0.0, device=device)

        # 5.2 Objectness（质量感知）：用匹配对的 IoU 引导正样本的 obj target
        obj_target = fg_mask.float().unsqueeze(-1)  # [B, N, 1]
        if num_fg > 0:
            # 使用标准 IoU 作为质量（与回归 iou_type 无关）
            pred_bboxes_fg = pred_bboxes[fg_mask]
            iou_mat_obj = bboxes_iou(pred_bboxes_fg, matched_gt_bboxes, xywh=True, iou_type='iou')
            iou_vec_obj = torch.diag(iou_mat_obj).clamp(0.0, 1.0).unsqueeze(-1)  # [num_fg, 1]
            obj_target_flat = obj_target.view(-1, 1)
            fg_flat = fg_mask.view(-1)
            obj_target_flat[fg_flat] = iou_vec_obj.detach()
            obj_target = obj_target_flat.view_as(obj_target)
        obj_bce = self.bce_loss(pred_obj, obj_target)  # [B, N, 1]
        pos_mask = fg_mask.unsqueeze(-1)
        # 正样本：按前景数归一
        pos_bce_sum = obj_bce[pos_mask].sum()
        # 负样本：按负样本总数归一，并给一个较小权重，避免规模碾压正样本
        neg_bce_sum = obj_bce[~pos_mask].sum()

        # 6) 规范化并汇总（稳定总损失尺度）
        denom_fg = max(1, int(num_fg.item()) if hasattr(num_fg, 'item') else int(num_fg))
        bs = preds.shape[0]
        # 记录一些诊断指标
        num_fg_scalar = float(denom_fg)
        pos_per_img = float(num_fg_scalar / max(1, bs))
        denom_priors = max(1, num_priors * bs)

        loss_cls_norm = loss_cls / denom_fg
        loss_iou_norm = loss_iou / denom_fg
        loss_l1_wh_norm = loss_l1_wh / denom_fg
        # objectness：分离正/负归一，再以较小权重融合负样本，抑制初期巨量负样本导致的爆表
        num_bg = max(1, num_priors * bs - denom_fg)
        loss_obj_pos_norm = pos_bce_sum / denom_fg
        loss_obj_neg_norm = neg_bce_sum / num_bg
        loss_obj_norm = loss_obj_pos_norm + float(self.neg_obj_weight) * loss_obj_neg_norm

        # 若配置了延迟启用 L1，则在未到达阈值前置零权重
        effective_l1_weight = self.l1_wh_weight
        if self.l1_enable_after_steps > 0 and self._global_step < self.l1_enable_after_steps:
            effective_l1_weight = 0.0

        total_loss = (
            loss_cls_norm + self.reg_weight * loss_iou_norm + loss_obj_norm
            + effective_l1_weight * loss_l1_wh_norm
        )

        return {
            'total_loss': total_loss,
            'loss_cls': loss_cls_norm,
            'loss_iou': loss_iou_norm,
            'loss_obj': loss_obj_norm,
            'loss_l1_wh': loss_l1_wh_norm,
            # 诊断信息：前景数与每图前景数（便于判断匹配强度与归一化尺度）
            'num_fg': torch.tensor(num_fg_scalar, device=device),
            'pos_per_img': torch.tensor(pos_per_img, device=device),
        }

    # 可选：由训练循环传入全局 step，用于 L1 门控等
    def set_global_step(self, global_step: int):
        try:
            self._global_step = int(global_step)
        except Exception:
            pass

    def _decode_and_flatten_preds(self, preds_list):
        """
        将YOLO Head输出的特征图列表解码并展平为 [B, N, 5+C] 的格式。
        """
        device = preds_list[0].device
        dtype = preds_list[0].dtype
        
        # 生成或获取先验网格和步幅
        priors, expanded_strides = self._get_priors(device, dtype, [p.shape[2:] for p in preds_list])

        # 展平所有尺度的预测
        cls_preds_flat = []
        reg_preds_flat = []
        obj_preds_flat = []

        for pred in preds_list:
            B, C, H, W = pred.shape
            # [B, 4+1+C, H, W] -> [B, H, W, 4+1+C] -> [B, H*W, 4+1+C]
            pred = pred.permute(0, 2, 3, 1).reshape(B, H * W, C)
            
            reg_preds_flat.append(pred[..., :4])
            obj_preds_flat.append(pred[..., 4:5])
            cls_preds_flat.append(pred[..., 5:])

        cls_preds_flat = torch.cat(cls_preds_flat, dim=1)
        reg_preds_flat = torch.cat(reg_preds_flat, dim=1)
        obj_preds_flat = torch.cat(obj_preds_flat, dim=1)

        # 解码回归预测: (x_center, y_center, w, h)
        # xy的解码: (grid_coord + offset) * stride
        # wh的解码: exp(log_wh) * stride
        box_xy = (priors.unsqueeze(0) + reg_preds_flat[..., :2]) * expanded_strides.unsqueeze(0)
        box_wh = torch.exp(reg_preds_flat[..., 2:]) * expanded_strides.unsqueeze(0)
        
        box_preds_decoded = torch.cat((box_xy, box_wh), dim=-1)

        # 拼接所有解码后的预测
        final_preds = torch.cat((
            box_preds_decoded,
            obj_preds_flat,
            cls_preds_flat,
        ), dim=-1)

        return final_preds, priors, expanded_strides

    def _get_priors(self, device, dtype, featmap_sizes):
        """
        生成或从缓存中获取先验网格和步幅。
        """
        cache_key = (tuple(tuple(s) for s in featmap_sizes), self.strides, device, dtype)
        if cache_key in self.priors_cache:
            return self.priors_cache[cache_key]

        priors_list = []
        strides_list = []
        
        for stride, (h, w) in zip(self.strides, featmap_sizes):
            grid_y, grid_x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij')
            
            # 将网格坐标和步幅展平
            # 注意：YOLOX的先验是 (grid_x, grid_y)，而不是 (grid_y, grid_x)
            priors = torch.stack((grid_x.flatten(), grid_y.flatten()), 1)
            strides = torch.full((len(priors), 1), stride)
            
            priors_list.append(priors)
            strides_list.append(strides)

        final_priors = torch.cat(priors_list).to(device=device, dtype=dtype)
        final_strides = torch.cat(strides_list).to(device=device, dtype=dtype)
        
        self.priors_cache[cache_key] = (final_priors, final_strides)
        return final_priors, final_strides