# -*- coding: utf-8 -*-
"""
批量 mAP 评估脚本：
- 基于配置文件构建模型与数据集（优先 val split）
- 遍历指定的权重文件（目录+pattern 或 显式列表）
- 每个权重在固定 decode/NMS 参数下跑一次评估，输出 CSV/JSON 结果
- 支持 GPU 批量推理（可选 AMP）、可配置 DataLoader（num_workers/pin_memory）

注意：
- 默认使用与训练/推理一致的坐标系（模型输入空间，已 letterbox/resize 后的像素坐标）。
- 数据读取采用逐样本评估，避免与训练期 collate/pad 差异导致的对齐问题。

示例（PowerShell）：
    # 评估指定目录下的所有 epoch 权重（按文件名排序），仅取前 500 张 val，批量推理提升 GPU 占用
  python tools/eval_map_batch.py `
    --config configs/yolox_s_coco_pretrain_stage1.py `
    --ckpt-dir outputs/checkpoints `
    --pattern yolox_s_coco_pretrain_stage2_epoch*.pt `
    --split val --num 500 `
    --score-thr 0.30 --nms-thr 0.65 `
    --score-alpha 0.5 --obj-temp 1.0 --cls-temp 1.0 `
        --eval-batch-size 8 --num-workers 0 --pin-memory `
        --amp `
        --out-dir outputs/eval_map

  # 或明确列出若干权重
  python tools/eval_map_batch.py `
    --config configs/yolox_s_coco_pretrain_stage1.py `
    --ckpts outputs/checkpoints/yolox_s_coco_pretrain_stage2_epoch0009.pt `
            outputs/checkpoints/yolox_s_coco_pretrain_stage2_epoch0011.pt `
    --split val --num 200 `
    --out-dir outputs/eval_map
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import List

import torch
from torch.utils.data import DataLoader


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
    if v in {"none", "null", "na", "-"}:
        return None
    try:
        return float(v)
    except Exception:
        raise ValueError(f"无法解析 --score-alpha: {value}")


def find_checkpoints(ckpt_dir: Path, pattern: str) -> List[Path]:
    paths = list(ckpt_dir.glob(pattern))
    # 尝试按文件名中的数字排序（例如 epoch0009.pt < epoch0011.pt）
    def sort_key(p: Path):
        s = p.stem
        digits = ''.join(ch for ch in s if ch.isdigit())
        return (len(digits), digits, s)
    return sorted(paths, key=sort_key)


def to_xyxy(boxes_cxcywh: torch.Tensor):
    cx, cy, w, h = boxes_cxcywh[:, 0], boxes_cxcywh[:, 1], boxes_cxcywh[:, 2], boxes_cxcywh[:, 3]
    x1 = cx - w / 2.0
    y1 = cy - h / 2.0
    x2 = cx + w / 2.0
    y2 = cy + h / 2.0
    return torch.stack([x1, y1, x2, y2], dim=1)


def main():
    ROOT = Path(__file__).resolve().parents[1]
    if str(ROOT) not in sys.path:
        sys.path.append(str(ROOT))

    parser = argparse.ArgumentParser(description="Batch mAP Evaluation")
    parser.add_argument("--config", type=str, required=True, help="实验配置文件 (.py)")
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--ckpt-dir", type=str, help="权重目录")
    g.add_argument("--ckpts", type=str, nargs="+", help="若干权重文件")
    parser.add_argument("--pattern", type=str, default="*.pt", help="当使用 --ckpt-dir 时匹配的文件通配")
    parser.add_argument("--split", type=str, default="val", choices=["train", "val"], help="评估数据 split")
    parser.add_argument("--num", type=int, default=500, help="最多评估多少张样本（按数据集前缀截断）")
    # decode/NMS 参数（与 infer.py 对齐）
    parser.add_argument("--score-thr", type=float, default=0.30)
    parser.add_argument("--nms-thr", type=float, default=0.65)
    parser.add_argument("--score-alpha", type=str, default="0.5", help="none 为严格乘法")
    parser.add_argument("--obj-temp", type=float, default=1.0)
    parser.add_argument("--cls-temp", type=float, default=1.0)
    parser.add_argument("--class-agnostic", action="store_true")
    # 推理/加载器设置
    parser.add_argument("--eval-batch-size", type=int, default=1, help="评估时的 batch size（>1 将显著提升 GPU 利用率）")
    parser.add_argument("--num-workers", type=int, default=0, help="评估 DataLoader 的工作进程数（Windows 建议从 0/2 试起）")
    parser.add_argument("--pin-memory", action="store_true", help="DataLoader 启用 pin_memory 以加速 HtoD 拷贝")
    parser.add_argument("--amp", action="store_true", help="开启 autocast 混合精度（需要 GPU 可用）")
    # 输出
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "outputs" / "eval_map"))
    parser.add_argument("--save-json", action="store_true", help="是否保存每个权重的 JSON 结果")
    args = parser.parse_args()

    # 构建模型与数据集
    cfg_mod = load_config_module(args.config)
    from src.trainer.builder import TrainerBuilder
    if hasattr(cfg_mod, "config"):
        config = cfg_mod.config
    else:
        keys = ["trainer", "model", "train_loader", "val_loader", "optimizer", "scheduler", "loss_fn", "callbacks"]
        config = {k: getattr(cfg_mod, k) for k in keys if hasattr(cfg_mod, k)}

    builder = TrainerBuilder(config)
    trainer = builder.build()
    model = builder.model.eval()
    device = builder.device

    if args.split == "val" and getattr(builder, "val_loader", None) is not None:
        ds = builder.val_loader.dataset
    else:
        ds = builder.train_loader.dataset
    underlying = getattr(ds, "dataset", ds)

    # mAP 评估器
    from src.evaluater.mAP import MeanAveragePrecision
    num_classes = getattr(underlying, 'num_classes', getattr(cfg_mod, 'num_classes', 80))
    map_eval = MeanAveragePrecision(num_classes=num_classes)

    # decode/NMS
    from src.inference.postprocess import decode_and_nms
    score_alpha = parse_score_alpha(args.score_alpha)

    # 收集权重列表
    if args.ckpts:
        ckpt_paths = [Path(p) for p in args.ckpts]
    else:
        ckpt_paths = find_checkpoints(Path(args.ckpt_dir), args.pattern)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "summary.csv"
    write_header = not csv_path.exists()
    with csv_path.open("a", encoding="utf-8") as fcsv:
        if write_header:
            fcsv.write("checkpoint,mAP," + ",".join([f"mAP@{t:.2f}" for t in map_eval.iou_thresholds]) + "\n")

    # 遍历各权重
        for ckpt_path in ckpt_paths:
            # 加载权重
            from src.trainer.checkpoint import CheckpointHandler
            ckpt = CheckpointHandler.load(str(ckpt_path))
            state_dict = CheckpointHandler.extract_model_state_dict(ckpt)
            if state_dict is None and isinstance(ckpt, dict):
                state_dict = ckpt.get("model_state_dict")
            if state_dict is None:
                print(f"[skip] 无法解析 state_dict: {ckpt_path}")
                continue
            missing, unexpected = model.load_state_dict(state_dict, strict=False)
            if missing:
                print(f"[load_state] missing keys: {len(missing)} (前5个): {missing[:5]}")
            if unexpected:
                print(f"[load_state] unexpected keys: {len(unexpected)} (前5个): {unexpected[:5]}")

            map_eval.reset()

            # 构建评估 DataLoader（批量推理以提高 GPU 利用率）
            def _collate(batch):
                imgs = [b[0] for b in batch]
                tgts = [b[1] for b in batch]
                return torch.stack(imgs, dim=0), tgts

            loader = DataLoader(
                ds,
                batch_size=max(1, int(args.eval_batch_size)),
                shuffle=False,
                num_workers=max(0, int(args.num_workers)),
                pin_memory=bool(args.pin_memory),
                collate_fn=_collate,
            )

            processed = 0
            use_amp = bool(args.amp) and (device.type == 'cuda')
            amp_autocast = torch.autocast(device_type='cuda', dtype=torch.float16) if use_amp else torch.autocast(enabled=False, device_type='cpu')

            with torch.no_grad():
                for imgs, tgts in loader:
                    if processed >= int(args.num):
                        break
                    bsz = imgs.shape[0]
                    remaining = int(args.num) - processed
                    if bsz > remaining:
                        imgs = imgs[:remaining]
                        tgts = tgts[:remaining]
                        bsz = imgs.shape[0]

                    imgs = imgs.to(device, non_blocking=bool(args.pin_memory))
                    with amp_autocast:
                        outputs = model(imgs)
                        preds_list = decode_and_nms(
                            outputs,
                            score_thresh=float(args.score_thr),
                            nms_thresh=float(args.nms_thr),
                            obj_temp=float(args.obj_temp),
                            cls_temp=float(args.cls_temp),
                            score_alpha=score_alpha,
                            class_agnostic=bool(args.class_agnostic),
                        )

                    # 逐图组装 mAP 输入
                    preds_for_map = []
                    tgts_for_map = []
                    for i in range(bsz):
                        p = preds_list[i].detach().cpu() if preds_list and preds_list[i].numel() > 0 else torch.empty((0, 6))
                        pred_dict = {
                            'boxes': p[:, :4] if p.numel() > 0 else torch.empty((0, 4)),
                            'scores': p[:, 4] if p.numel() > 0 else torch.empty((0,)),
                            'labels': p[:, 5].long() if p.numel() > 0 else torch.empty((0,), dtype=torch.long),
                        }

                        tgt = tgts[i]
                        boxes_cxcywh = tgt.get('boxes') if isinstance(tgt, dict) else None
                        labels = tgt.get('labels') if isinstance(tgt, dict) else None
                        if boxes_cxcywh is None or labels is None:
                            tgt_dict = {'boxes': torch.empty((0, 4)), 'labels': torch.empty((0,), dtype=torch.long)}
                        else:
                            boxes_xyxy = to_xyxy(boxes_cxcywh.float())
                            tgt_dict = {'boxes': boxes_xyxy.cpu(), 'labels': labels.long().cpu()}

                        preds_for_map.append(pred_dict)
                        tgts_for_map.append(tgt_dict)

                    map_eval.update(preds_for_map, tgts_for_map)
                    processed += bsz

            results = map_eval.compute()
            if not results:
                print(f"[warn] 结果为空：{ckpt_path}")
                continue

            # 写入 CSV
            row = [str(ckpt_path), f"{results.get('mAP', 0.0):.6f}"]
            row += [f"{results.get(f'mAP@{t:.2f}', 0.0):.6f}" for t in map_eval.iou_thresholds]
            fcsv.write(",".join(row) + "\n")
            fcsv.flush()

            if args.save_json:
                json_path = out_dir / f"{ckpt_path.stem}_map.json"
                with json_path.open("w", encoding="utf-8") as fj:
                    json.dump(results, fj, indent=2)

            print(f"[done] {ckpt_path.name} mAP={results.get('mAP', 0.0):.4f}")


if __name__ == "__main__":
    main()
