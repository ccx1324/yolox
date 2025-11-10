# -*- coding: utf-8 -*-
"""
离线推理脚本：
- 基于配置文件构建模型
- 加载权重 (--weights)
- 从 train/val 数据集中取前 N 张做推理，并保存可视化

用法示例：
  python tools/infer.py --config configs/yolox_s_coco_pretrain_stage1.py \
      --weights outputs/checkpoints/yolox_s_coco_pretrain_stage1_epoch0030.pt \
      --split val --num 20 --score-thr 0.3 --save-dir outputs/infer_pretrain_s1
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


def main():
    ROOT = Path(__file__).resolve().parents[1]
    if str(ROOT) not in sys.path:
        sys.path.append(str(ROOT))

    parser = argparse.ArgumentParser(description="YOLOX Offline Inference")
    parser.add_argument("--config", type=str, required=True, help="实验配置文件路径 (.py)")
    parser.add_argument("--weights", type=str, required=True, help="权重文件 (.pt)")
    parser.add_argument("--split", type=str, default="val", choices=["train", "val"], help="选择推理的数据 split")
    parser.add_argument("--num", type=int, default=20, help="推理多少张样本")
    parser.add_argument("--score-thr", type=float, default=0.3, help="置信度阈值 (obj*cls)")
    parser.add_argument("--nms-thr", type=float, default=0.65, help="NMS 阈值")
    parser.add_argument("--class-agnostic", action="store_true", help="是否使用类无关 NMS")
    # 可选增强参数：默认保持与现有行为一致
    parser.add_argument("--obj-temp", type=float, default=1.0, help="obj 温度缩放（>1 降低极端高分），默认 1.0 不改变")
    parser.add_argument("--cls-temp", type=float, default=1.0, help="cls 温度缩放，默认 1.0 不改变")
    parser.add_argument("--score-alpha", type=str, default="0.5", help="置信度融合 obj^a * cls^(1-a)；传 none 使用严格乘法 obj*cls；默认 0.5（sqrt 融合）")
    parser.add_argument("--save-dir", type=str, default=str(ROOT / "outputs" / "infer"), help="可视化保存目录")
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
    # 只用 build 的副作用构建 model/loader/device 等
    trainer = builder.build()

    # 加载权重
    from src.trainer.checkpoint import CheckpointHandler
    ckpt = CheckpointHandler.load(args.weights)
    state_dict = CheckpointHandler.extract_model_state_dict(ckpt)
    if state_dict is None:
        # 兼容：若整个 ckpt 就是 state_dict
        if isinstance(ckpt, dict):
            state_dict = ckpt.get('model_state_dict', None)
    if state_dict is None:
        raise RuntimeError(f"无法从 {args.weights} 解析出模型 state_dict")
    builder.model.load_state_dict(state_dict, strict=False)
    model = builder.model
    device = builder.device
    model.eval()

    # 选择数据集
    if args.split == 'val' and getattr(builder, 'val_loader', None) is not None:
        ds = builder.val_loader.dataset
    else:
        ds = builder.train_loader.dataset
    underlying = getattr(ds, 'dataset', ds)

    # 推理与可视化
    from src.inference.postprocess import decode_and_nms
    from src.utils.show import Visualizer

    # 自动探测反归一化参数
    denorm_mean, denorm_std = None, None
    try:
        ops = getattr(getattr(underlying, 'transforms', None), 'transforms', None)
        if ops is not None:
            for op in ops:
                if op.__class__.__name__ == 'NormalizeTransform':
                    denorm_mean = getattr(op, 'mean', None)
                    denorm_std = getattr(op, 'std', None)
                    break
    except Exception:
        pass
    # 类名
    class_names = getattr(underlying, 'class_names', [f"class_{i}" for i in range(getattr(underlying, 'num_classes', 80))])
    viz = Visualizer(class_names=class_names, denorm_mean=denorm_mean, denorm_std=denorm_std)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # 解析 score_alpha（支持 none）
    def _parse_score_alpha(val: str | float | None):
        if val is None:
            return None
        if isinstance(val, (int, float)):
            return float(val)
        v = str(val).strip().lower()
        if v in {"none", "null", "na", "-"}:
            return None
        try:
            return float(v)
        except Exception:
            raise ValueError(f"无法解析 --score-alpha: {val}")

    score_alpha = _parse_score_alpha(args.score_alpha)

    def _to_xyxy(boxes_cxcywh: torch.Tensor):
        cx, cy, w, h = boxes_cxcywh[:, 0], boxes_cxcywh[:, 1], boxes_cxcywh[:, 2], boxes_cxcywh[:, 3]
        x1 = cx - w / 2.0
        y1 = cy - h / 2.0
        x2 = cx + w / 2.0
        y2 = cy + h / 2.0
        return torch.stack([x1, y1, x2, y2], dim=1)

    count = min(args.num, len(ds))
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
                obj_temp=float(args.obj_temp),
                cls_temp=float(args.cls_temp),
                score_alpha=score_alpha,
                class_agnostic=bool(args.class_agnostic),
            )
            preds0 = preds[0].detach().cpu() if preds and preds[0].numel() > 0 else torch.empty((0, 6))

            # 生成 GT 可视化条目（若有标注）
            boxes_cxcywh = tgt.get('boxes') if isinstance(tgt, dict) else None
            labels = tgt.get('labels') if isinstance(tgt, dict) else None
            conf = tgt.get('cls_confidence') if isinstance(tgt, dict) else None

            if boxes_cxcywh is not None and labels is not None and boxes_cxcywh.numel() > 0:
                boxes_xyxy = _to_xyxy(boxes_cxcywh.float())
                if conf is None:
                    conf = torch.ones((boxes_xyxy.shape[0],), dtype=torch.float32)
                targets_vis = torch.cat([
                    labels.view(-1, 1).float(),
                    boxes_xyxy.float(),
                    conf.view(-1, 1).float()
                ], dim=1)
                viz.show_side_by_side_predictions_targets(
                    img,
                    targets_vis,
                    preds0,
                    score_threshold=float(args.score_thr),
                    save_path=str(save_dir / file_name)
                )
            else:
                viz.show_image_with_predictions(
                    img,
                    preds0,
                    score_threshold=float(args.score_thr),
                    save_path=str(save_dir / file_name)
                )

    print(f"推理完成，结果保存在: {save_dir}")


if __name__ == "__main__":
    main()
# # -*- coding: utf-8 -*-
# # 简洁推理脚本：加载权重，对单图/文件夹做预测，可调整 decode/NMS 参数并保存可视化
# # 用法示例（PowerShell）：
# #   python tools\infer.py --config configs\yolox_s_50img_500ep_exp.py \
# #       --ckpt path\to\weights.pth --images path\to\imgs\ --save-dir outputs\infer \
# #       --score-thr 0.3 --nms-thr 0.45 --class-agnostic --obj-temp 1.2 --cls-temp 1.5 --score-alpha 0.6

# import argparse
# import importlib.util
# import sys
# from pathlib import Path
# import torch
# import os


# def load_config_module(config_path: str):
#     config_path = Path(config_path).resolve()
#     if not config_path.exists():
#         raise FileNotFoundError(f"找不到配置文件: {config_path}")
#     spec = importlib.util.spec_from_file_location("exp_config", str(config_path))
#     module = importlib.util.module_from_spec(spec)
#     assert spec and spec.loader
#     spec.loader.exec_module(module)
#     return module


# def build_model_from_config(cfg_mod):
#     # 读取顶层 config 或分离字段
#     if hasattr(cfg_mod, "config"):
#         cfg = cfg_mod.config
#     else:
#         keys = ["model"]
#         cfg = {k: getattr(cfg_mod, k) for k in keys if hasattr(cfg_mod, k)}
#     # 仅构建模型
#     from src.trainer.builder import _import_class
#     model_cfg = cfg["model"]
#     ModelClass = _import_class(model_cfg['class'])
#     params = model_cfg.get('params', {})
#     model = ModelClass(**params)
#     return model


# def iter_images(path: Path):
#     if path.is_file():
#         yield path
#     else:
#         for p in sorted(path.rglob("*")):
#             if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
#                 yield p


# def build_preprocess(cfg_mod):
#     # 尝试读取 config 的 input_size
#     input_size = getattr(cfg_mod, 'input_size', (640, 640))
#     from src.data.data_augment import (
#         ComposeTransforms,
#         ResizeTransform,
#         BoxFormatTransform,
#         ToTensorTransform,
#         NormalizeTransform,
#     )
#     # 推理阶段不做随机增强
#     tr = ComposeTransforms([
#         ResizeTransform(target_size=input_size, letterbox=True),
#         BoxFormatTransform(in_fmt='xyxy', out_fmt='cxcywh'),  # 仅占位，不会用到 label
#         ToTensorTransform(),
#         NormalizeTransform(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
#     ])
#     return tr


# def load_image(path: Path):
#     from PIL import Image
#     img = Image.open(str(path)).convert('RGB')
#     return img


# def main():
#     ROOT = Path(__file__).resolve().parents[1]
#     if str(ROOT) not in sys.path:
#         sys.path.append(str(ROOT))

#     parser = argparse.ArgumentParser(description="YOLOX Inference")
#     parser.add_argument('--config', type=str, required=True, help='模型配置 (.py)')
#     parser.add_argument('--ckpt', type=str, required=True, help='权重文件 (state_dict)')
#     parser.add_argument('--images', type=str, required=True, help='单张图片或文件夹')
#     parser.add_argument('--save-dir', type=str, default=str(ROOT / 'outputs' / 'infer'))
#     # decode/NMS 控制
#     parser.add_argument('--score-thr', type=float, default=0.3)
#     parser.add_argument('--nms-thr', type=float, default=0.45)
#     parser.add_argument('--top-k', type=int, default=100)
#     parser.add_argument('--class-agnostic', action='store_true')
#     parser.add_argument('--obj-temp', type=float, default=1.0)
#     parser.add_argument('--cls-temp', type=float, default=1.0)
#     parser.add_argument('--score-alpha', type=float, default=0.5)
#     parser.add_argument('--min-box-area', type=float, default=0.0)
#     args = parser.parse_args()

#     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

#     # 构建模型并加载权重
#     cfg_mod = load_config_module(args.config)
#     model = build_model_from_config(cfg_mod).to(device).eval()
#     state = torch.load(args.ckpt, map_location=device)
#     missing, unexpected = model.load_state_dict(state, strict=False)
#     if missing:
#         print(f"[load_state] missing keys: {len(missing)} (展示前5个): {missing[:5]}")
#     if unexpected:
#         print(f"[load_state] unexpected keys: {len(unexpected)} (展示前5个): {unexpected[:5]}")

#     # 预处理、可视化器
#     preprocess = build_preprocess(cfg_mod)
#     from src.utils.show import Visualizer
#     viz = Visualizer(class_names=[f'class_{i}' for i in range(getattr(cfg_mod, 'num_classes', 80))])

#     # 推理
#     from src.inference.postprocess import decode_and_nms
#     save_dir = Path(args.save_dir)
#     save_dir.mkdir(parents=True, exist_ok=True)

#     for img_path in iter_images(Path(args.images)):
#         pil_img = load_image(img_path)
#         # 预处理到张量
#         img_t, _ = preprocess(pil_img, {'boxes': torch.zeros(0,4), 'labels': torch.zeros(0, dtype=torch.long)})
#         with torch.no_grad():
#             outputs = model(img_t.unsqueeze(0).to(device))
#             preds = decode_and_nms(
#                 outputs,
#                 score_thresh=args.score_thr,
#                 nms_thresh=args.nms_thr,
#                 top_k=args.top_k,
#                 obj_temp=args.obj_temp,
#                 cls_temp=args.cls_temp,
#                 score_alpha=args.score_alpha,
#                 class_agnostic=args.class_agnostic,
#                 min_box_area=args.min_box_area,
#             )
#             pred0 = preds[0].detach().cpu() if preds else torch.empty((0, 6))
#         # 可视化保存
#         out_path = save_dir / img_path.name
#         viz.show_image_with_predictions(pil_img, pred0, save_path=str(out_path))
#         print(f"saved: {out_path}")

# if __name__ == '__main__':
#     main()
