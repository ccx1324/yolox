# -*- coding: utf-8 -*-
"""
独立推理测试脚本（不改动原有 infer.py）：
- 基于配置文件构建模型与数据集
- 加载权重 (--weights)
- 从 train/val 取前 N 张做推理并保存可视化
- 重点：支持严格乘法打分、温度缩放和类无关 NMS，便于对比重复框/多类混淆

用法示例（PowerShell）：
  python tools/infer_strict_test.py `
    --config configs/yolox_s_coco_pretrain_stage1.py `
    --weights outputs/checkpoints/yolox_s_coco_pretrain_stage2_epoch0009.pt `
    --split val --num 20 `
    --score-thr 0.5 --nms-thr 0.5 `
    --obj-temp 1.6 --cls-temp 1.0 `
    --score-alpha none `
    --class-agnostic `
    --save-dir outputs/infer_strict
"""

import argparse
import importlib.util
import sys
from pathlib import Path
import torch


def load_config_module(config_path: str):
    config_path = Path(config_path).resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"找不到配置文件: {config_path}")
    spec = importlib.util.spec_from_file_location("exp_config", str(config_path))
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def parse_score_alpha(value: str | float | None):
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    v = str(value).strip().lower()
    if v in {"none", "null", "na", "n", "-"}:
        return None
    try:
        return float(v)
    except Exception:
        raise ValueError(f"无法解析 --score-alpha: {value}")


def main():
    ROOT = Path(__file__).resolve().parents[1]
    if str(ROOT) not in sys.path:
        sys.path.append(str(ROOT))

    parser = argparse.ArgumentParser(description="YOLOX Inference (strict score / temp / class-agnostic)")
    parser.add_argument("--config", type=str, required=True, help="实验配置文件路径 (.py)")
    parser.add_argument("--weights", type=str, required=True, help="权重文件 (.pt)")
    parser.add_argument("--split", type=str, default="val", choices=["train", "val"], help="选择推理的数据 split")
    parser.add_argument("--num", type=int, default=20, help="推理多少张样本")
    # 后处理相关
    parser.add_argument("--score-thr", type=float, default=0.5, help="置信度阈值 (obj×cls)")
    parser.add_argument("--nms-thr", type=float, default=0.5, help="NMS 阈值")
    parser.add_argument("--obj-temp", type=float, default=1.6, help="obj 温度缩放（>1 降低过高 obj）")
    parser.add_argument("--cls-temp", type=float, default=1.0, help="cls 温度缩放")
    parser.add_argument("--score-alpha", type=str, default="none", help="score 融合系数；none 表示严格乘法 obj×cls")
    parser.add_argument("--class-agnostic", action="store_true", help="是否使用类无关 NMS")
    parser.add_argument("--top-k", type=int, default=100, help="每图最多保留的候选框")
    parser.add_argument("--min-box-area", type=float, default=0.0, help="过滤极小框（像素面积），0 表示不过滤")
    parser.add_argument("--save-dir", type=str, default=str(ROOT / "outputs" / "infer_strict"), help="可视化保存目录")
    args = parser.parse_args()

    cfg_mod = load_config_module(args.config)

    # 构建所需组件（不开始训练）
    from src.trainer.builder import TrainerBuilder
    if hasattr(cfg_mod, "config"):
        config = cfg_mod.config
    else:
        keys = ["trainer", "model", "train_loader", "val_loader", "optimizer", "scheduler", "loss_fn", "callbacks"]
        config = {k: getattr(cfg_mod, k) for k in keys if hasattr(cfg_mod, k)}

    builder = TrainerBuilder(config)
    trainer = builder.build()

    # 加载权重
    from src.trainer.checkpoint import CheckpointHandler
    ckpt = CheckpointHandler.load(args.weights)
    state_dict = CheckpointHandler.extract_model_state_dict(ckpt)
    if state_dict is None and isinstance(ckpt, dict):
        state_dict = ckpt.get("model_state_dict", None)
    if state_dict is None:
        raise RuntimeError(f"无法从 {args.weights} 解析出模型 state_dict")

    builder.model.load_state_dict(state_dict, strict=False)
    model = builder.model
    device = builder.device
    model.eval()

    # 选择数据集
    if args.split == "val" and getattr(builder, "val_loader", None) is not None:
        ds = builder.val_loader.dataset
    else:
        ds = builder.train_loader.dataset
    underlying = getattr(ds, "dataset", ds)

    # 推理与可视化
    from src.inference.postprocess import decode_and_nms
    from src.utils.show import Visualizer

    # 自动探测反归一化参数
    denorm_mean, denorm_std = None, None
    try:
        ops = getattr(getattr(underlying, "transforms", None), "transforms", None)
        if ops is not None:
            for op in ops:
                if op.__class__.__name__ == "NormalizeTransform":
                    denorm_mean = getattr(op, "mean", None)
                    denorm_std = getattr(op, "std", None)
                    break
    except Exception:
        pass

    # 类名
    class_names = getattr(underlying, "class_names", [f"class_{i}" for i in range(getattr(underlying, "num_classes", 80))])
    viz = Visualizer(class_names=class_names, denorm_mean=denorm_mean, denorm_std=denorm_std)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    def _to_xyxy(boxes_cxcywh: torch.Tensor):
        cx, cy, w, h = boxes_cxcywh[:, 0], boxes_cxcywh[:, 1], boxes_cxcywh[:, 2], boxes_cxcywh[:, 3]
        x1 = cx - w / 2.0
        y1 = cy - h / 2.0
        x2 = cx + w / 2.0
        y2 = cy + h / 2.0
        return torch.stack([x1, y1, x2, y2], dim=1)

    # 解析 score_alpha（支持 none）
    score_alpha = parse_score_alpha(args.score_alpha)

    count = min(int(args.num), len(ds))
    with torch.no_grad():
        for i in range(count):
            img, tgt = ds[i]
            file_name = f"{args.split}_{i:05d}.jpg"

            # 预测
            outputs = model(img.unsqueeze(0).to(device))
            preds = decode_and_nms(
                outputs,
                score_thresh=float(args.score_thr),
                nms_thresh=float(args.nms_thr),
                top_k=int(args.top_k),
                obj_temp=float(args.obj_temp),
                cls_temp=float(args.cls_temp),
                score_alpha=score_alpha,  # None 表示严格乘法 obj×cls
                class_agnostic=bool(args.class_agnostic),
                min_box_area=float(args.min_box_area),
            )
            preds0 = preds[0].detach().cpu() if preds and preds[0].numel() > 0 else torch.empty((0, 6))

            # 生成 GT 可视化条目（若有标注）
            boxes_cxcywh = tgt.get("boxes") if isinstance(tgt, dict) else None
            labels = tgt.get("labels") if isinstance(tgt, dict) else None
            conf = tgt.get("cls_confidence") if isinstance(tgt, dict) else None

            if boxes_cxcywh is not None and labels is not None and boxes_cxcywh.numel() > 0:
                boxes_xyxy = _to_xyxy(boxes_cxcywh.float())
                if conf is None:
                    conf = torch.ones((boxes_xyxy.shape[0],), dtype=torch.float32)
                targets_vis = torch.cat([
                    labels.view(-1, 1).float(),
                    boxes_xyxy.float(),
                    conf.view(-1, 1).float(),
                ], dim=1)
                viz.show_side_by_side_predictions_targets(
                    img,
                    targets_vis,
                    preds0,
                    score_threshold=float(args.score_thr),
                    save_path=str(save_dir / file_name),
                )
            else:
                viz.show_image_with_predictions(
                    img,
                    preds0,
                    score_threshold=float(args.score_thr),
                    save_path=str(save_dir / file_name),
                )

    print(f"推理完成，结果保存在: {save_dir}")


if __name__ == "__main__":
    main()
