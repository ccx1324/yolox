#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""单张图片即时推理可视化脚本

用法 (PowerShell):
  python tools/infer_single.py `
    --config configs/yolox_s_coco_pretrain_stage2.py `
    --weights outputs/checkpoints/yolox_s_coco_pretrain_stage2_epoch0014.pt `
        --image "C:\\Users\\24244\\Downloads\\pexels-cottonbro-7396515.jpg" `
    --out outputs/single_infer `
    --score-thr 0.30 --nms-thr 0.65 --score-alpha 0.5

特性:
  - 读取配置构建模型，加载指定权重
  - 自动使用配置中的输入尺寸 (input_size / 或从 transforms Resize 中推断)
  - 应用与训练一致的 Normalize/Resize(letterbox) 预处理
  - 支持 decode_and_nms 的可调参数: score_thresh, nms_thresh, obj/cls 温度, score_alpha, class_agnostic
  - 使用 Visualizer 输出检测结果 (自动反归一化)
    - 支持单类预测（按类名或类索引过滤）
    - 支持对整个文件夹里的所有图片批量推理

注意:
  - COCO 类别名自动从数据集或配置推断；若不可用则生成占位名
  - 权重需是包含 model_state_dict 的 .pt
"""

from __future__ import annotations
import argparse
import importlib.util
from pathlib import Path
import sys
import torch
from PIL import Image


def load_config_module(config_path: str):
    p = Path(config_path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"配置文件不存在: {p}")
    spec = importlib.util.spec_from_file_location("exp_config", str(p))
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def parse_score_alpha(val: str | float | None):
    if val is None:
        return 0.5
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip().lower()
    if s in {"none", "null", "na", "-"}:
        return None
    try:
        return float(s)
    except Exception:
        raise ValueError(f"无法解析 score-alpha: {val}")


def build_model_and_transforms(cfg_mod):
    # 读取配置 dict
    if hasattr(cfg_mod, 'config'):
        config = cfg_mod.config
    else:
        keys = ["trainer", "model", "train_loader", "val_loader", "optimizer", "scheduler", "loss_fn", "callbacks"]
        config = {k: getattr(cfg_mod, k) for k in keys if hasattr(cfg_mod, k)}

    from src.trainer.builder import TrainerBuilder
    builder = TrainerBuilder(config)
    trainer = builder.build()  # 构建后 model/device 就绪
    model = builder.model.eval()
    device = builder.device

    # 推断输入尺寸：优先 config 中 input_size，其次 ResizeTransform
    input_size = getattr(cfg_mod, 'input_size', None)
    if input_size is None:
        try:
            # 从 train_loader transforms 中找 ResizeTransform
            tl = config.get('train_loader', {})
            ds_cfg = tl.get('dataset')
            if ds_cfg and isinstance(ds_cfg, dict):
                transforms = ds_cfg.get('params', {}).get('transforms', None)
                ops = getattr(transforms, 'transforms', None)
                if ops:
                    for op in ops:
                        if op.__class__.__name__ == 'ResizeTransform':
                            input_size = getattr(op, 'target_size', None)
                            break
        except Exception:
            pass
    if input_size is None:
        input_size = (640, 640)

    # 获取 Normalize 的 mean/std 以便反归一化显示
    denorm_mean, denorm_std = None, None
    try:
        tl = config.get('train_loader', {})
        ds_cfg = tl.get('dataset')
        transforms = ds_cfg.get('params', {}).get('transforms', None) if isinstance(ds_cfg, dict) else None
        ops = getattr(transforms, 'transforms', None)
        if ops:
            for op in ops:
                if op.__class__.__name__ == 'NormalizeTransform':
                    denorm_mean = getattr(op, 'mean', None)
                    denorm_std = getattr(op, 'std', None)
                    break
    except Exception:
        pass

    # 类别名: 尝试从数据集 dataset.class_names
    class_names = None
    try:
        if builder.train_loader is not None:
            ds = builder.train_loader.dataset
            underlying = getattr(ds, 'dataset', ds)
            class_names = getattr(underlying, 'class_names', None)
    except Exception:
        pass
    if class_names is None:
        num_classes = getattr(cfg_mod, 'num_classes', 80)
        class_names = [f"class_{i}" for i in range(num_classes)]

    return model, device, input_size, class_names, denorm_mean, denorm_std


def preprocess_image(img_path: str, input_size, mean=None, std=None):
    from src.data.data_augment import ResizeTransform, ToTensorTransform, NormalizeTransform
    # 加载原始图片 (RGB)
    img = Image.open(img_path).convert('RGB')
    orig_w, orig_h = img.size
    # letterbox resize
    resize_op = ResizeTransform(target_size=input_size, letterbox=True)
    img_resized, _ = resize_op(img, {})  # transforms 兼容调用 (pil, target dict)
    # ToTensor + Normalize (使用 ImageNet 标准，如未从配置传入)
    tensor_op = ToTensorTransform()
    _mean = mean if mean is not None else [0.485, 0.456, 0.406]
    _std = std if std is not None else [0.229, 0.224, 0.225]
    norm_op = NormalizeTransform(mean=_mean, std=_std)
    img_tensor, _ = tensor_op(img_resized, {})
    img_tensor, _ = norm_op(img_tensor, {})
    return img_tensor, (orig_w, orig_h), img


def main():
    parser = argparse.ArgumentParser(description="Single Image / Folder Inference")
    parser.add_argument('--config', type=str, required=True, help='配置文件路径')
    parser.add_argument('--weights', type=str, required=True, help='模型权重 (ckpt .pt)')
    ing = parser.add_mutually_exclusive_group(required=True)
    ing.add_argument('--image', type=str, help='待推理图片路径')
    ing.add_argument('--images-dir', type=str, help='包含多张图片的文件夹路径')
    parser.add_argument('--exts', type=str, default='jpg,jpeg,png,bmp', help='当传入文件夹时的图片扩展名列表，逗号分隔')
    parser.add_argument('--recursive', action='store_true', help='当传入文件夹时，是否递归子目录')
    parser.add_argument('--out', type=str, default='outputs/single_infer', help='输出目录')
    parser.add_argument('--score-thr', type=float, default=0.30)
    parser.add_argument('--nms-thr', type=float, default=0.65)
    parser.add_argument('--score-alpha', type=str, default='0.5', help='none 表示严格乘法 obj*cls')
    parser.add_argument('--obj-temp', type=float, default=1.0)
    parser.add_argument('--cls-temp', type=float, default=1.0)
    parser.add_argument('--class-agnostic', action='store_true')
    # 单类预测过滤
    parser.add_argument('--only-class', type=str, default=None, help='仅保留此类名的结果（例如 person）')
    parser.add_argument('--only-class-idx', type=int, default=None, help='仅保留此类索引的结果（0-based）')
    args = parser.parse_args()

    ROOT = Path(__file__).resolve().parents[1]
    if str(ROOT) not in sys.path:
        sys.path.append(str(ROOT))

    cfg_mod = load_config_module(args.config)
    model, device, input_size, class_names, denorm_mean, denorm_std = build_model_and_transforms(cfg_mod)

    # 加载权重
    from src.trainer.checkpoint import CheckpointHandler
    ckpt = CheckpointHandler.load(args.weights)
    state_dict = CheckpointHandler.extract_model_state_dict(ckpt)
    if state_dict is None and isinstance(ckpt, dict):
        state_dict = ckpt.get('model_state_dict')
    if state_dict is None:
        raise RuntimeError('无法从权重文件提取 model_state_dict')
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"[load] missing keys: {len(missing)} (前5): {missing[:5]}")
    if unexpected:
        print(f"[load] unexpected keys: {len(unexpected)} (前5): {unexpected[:5]}")

    # 解析单类过滤目标
    target_cls_idx = None
    # 通过 getattr 安全读取参数
    only_class_idx = getattr(args, 'only_class_idx', None)
    only_class_name = getattr(args, 'only_class', None)
    if only_class_idx is not None:
        target_cls_idx = int(only_class_idx)
    elif only_class_name is not None:
        try:
            target_cls_idx = int(only_class_name)
        except Exception:
            # 按名称查找
            name_lower = only_class_name.strip().lower()
            for i, n in enumerate(class_names):
                if str(n).lower() == name_lower:
                    target_cls_idx = i
                    break
            if target_cls_idx is None:
                print(f"[warn] 未找到类名 {only_class_name}，将忽略单类过滤")

    from src.utils.show import Visualizer
    viz = Visualizer(class_names=class_names, denorm_mean=denorm_mean, denorm_std=denorm_std)
    from src.inference.postprocess import decode_and_nms
    score_alpha = parse_score_alpha(args.score_alpha)

    # 构建待处理图片列表
    inputs = []
    if args.image:
        inputs = [Path(args.image)]
    else:
        dir_path = Path(args.images_dir)
        exts = {('.' + e.strip().lower()) for e in args.exts.split(',') if e.strip()}
        if args.recursive:
            for p in dir_path.rglob('*'):
                if p.is_file() and p.suffix.lower() in exts:
                    inputs.append(p)
        else:
            for p in dir_path.iterdir():
                if p.is_file() and p.suffix.lower() in exts:
                    inputs.append(p)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    import numpy as np
    total = len(inputs)
    for idx, img_path in enumerate(inputs, 1):
        # 预处理
        img_tensor, (orig_w, orig_h), pil_img = preprocess_image(str(img_path), input_size, mean=denorm_mean, std=denorm_std)
        # 推理
        img_tensor = img_tensor.unsqueeze(0).to(device)
        with torch.no_grad():
            outputs = model(img_tensor)
            preds = decode_and_nms(
                outputs,
                score_thresh=args.score_thr,
                nms_thresh=args.nms_thr,
                obj_temp=args.obj_temp,
                cls_temp=args.cls_temp,
                score_alpha=score_alpha,
                class_agnostic=args.class_agnostic,
            )
        pred = preds[0].detach().cpu() if preds and preds[0].numel() > 0 else torch.empty((0, 6))
        # 单类过滤
        if target_cls_idx is not None and pred.numel() > 0:
            mask = (pred[:, 5].long() == int(target_cls_idx))
            pred = pred[mask]

        # 可视化 (坐标从 letterbox 回原图)
        np_img = np.array(pil_img)  # RGB
        np_bgr = np_img[:, :, ::-1]
        save_path = out_dir / (img_path.stem + '_det.jpg')
        viz.show_inference_result(np_bgr, pred, input_size=input_size, score_threshold=args.score_thr, save_path=str(save_path))
        print(f"[ok] ({idx}/{total}) 推理完成: {save_path}")


if __name__ == '__main__':
    main()
