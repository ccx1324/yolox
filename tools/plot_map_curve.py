#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""绘制批量 mAP 评估曲线

读取由 tools/eval_map_batch.py 生成的 summary.csv，解析出：
  - epoch (从 checkpoint 文件名中提取 yolox_s_coco_pretrain_stage1_epoch0037.pt -> 37)
  - mAP (AP@[.50:.95] 平均)
  - mAP@0.50 (第一列阈值，对应 header mAP@0.50)

输出：
  - PNG 折线图 (map_curve.png) 位于同目录或指定 --out
  - 可选保存一份精简的 CSV（epoch,mAP,mAP50）供其他工具使用

用法示例 (PowerShell)：
  python tools/plot_map_curve.py `
    --csv outputs/eval_map_stage1/summary.csv `
    --out outputs/eval_map_stage1 `
    --save-thin

依赖：matplotlib，如未安装将给出友好提示。
"""

from __future__ import annotations
import re
import csv
import argparse
from pathlib import Path
from typing import List, Tuple


def extract_epoch(stem: str) -> int | None:
    """从 checkpoint stem 中提取 epoch 序号。支持以下形式：
    - yolox_s_coco_pretrain_stage1_epoch0037
    - 任意包含 epochXXXX 的名称
    """
    m = re.search(r"epoch(\d{1,4})", stem)
    if not m:
        return None
    return int(m.group(1))


def read_summary(csv_path: Path) -> Tuple[List[int], List[float], List[float]]:
    epochs: List[int] = []
    maps: List[float] = []
    map50s: List[float] = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header or len(header) < 3:
            raise ValueError("summary.csv 头部列不足，期望包含 checkpoint,mAP,mAP@0.50,...")
        # 找到 mAP@0.50 列索引（header 第二列是 mAP，后续是 mAP@0.50, mAP@0.55 ...）
        map50_idx = None
        for i, h in enumerate(header):
            if h.strip().startswith("mAP@0.50"):
                map50_idx = i
                break
        if map50_idx is None:
            raise ValueError("未找到 mAP@0.50 列，请检查 summary.csv 头部。")
        for row in reader:
            if len(row) < map50_idx + 1:
                continue
            ckpt = Path(row[0])
            ep = extract_epoch(ckpt.stem)
            if ep is None:
                # 跳过无法识别 epoch 的行（可能是 last.pt）
                continue
            try:
                mAP = float(row[1])
                mAP50 = float(row[map50_idx])
            except Exception:
                continue
            epochs.append(ep)
            maps.append(mAP)
            map50s.append(mAP50)
    # 按 epoch 排序（CSV 可能是追加顺序）
    packed = sorted(zip(epochs, maps, map50s), key=lambda x: x[0])
    epochs, maps, map50s = [list(t) for t in zip(*packed)] if packed else ([], [], [])
    return epochs, maps, map50s


def plot_curve(epochs: List[int], maps: List[float], map50s: List[float], out_dir: Path, title: str, save_thin: bool):
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib
        import matplotlib.pyplot as plt
    except Exception as e:
        print("[warn] 未安装 matplotlib，无法绘制图。请先安装: pip install matplotlib")
        return

    plt.figure(figsize=(9, 5))
    plt.plot(epochs, maps, marker='o', label='mAP (0.50:0.95)')
    plt.plot(epochs, map50s, marker='s', label='mAP@0.50')
    plt.xlabel('Epoch')
    plt.ylabel('Score')
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.legend()
    # 标注最后一个点
    if epochs:
        plt.annotate(f"{maps[-1]:.3f}", (epochs[-1], maps[-1]), textcoords="offset points", xytext=(6,6))
        plt.annotate(f"{map50s[-1]:.3f}", (epochs[-1], map50s[-1]), textcoords="offset points", xytext=(6,-12))
    png_path = out_dir / "map_curve.png"
    plt.tight_layout()
    plt.savefig(png_path, dpi=120)
    print(f"[ok] 曲线图已保存: {png_path}")

    if save_thin and epochs:
        thin_path = out_dir / "map_thin.csv"
        with thin_path.open("w", encoding="utf-8") as f:
            f.write("epoch,mAP,mAP50\n")
            for e, m1, m50 in zip(epochs, maps, map50s):
                f.write(f"{e},{m1:.6f},{m50:.6f}\n")
        print(f"[ok] 精简 CSV 已保存: {thin_path}")


def main():
    parser = argparse.ArgumentParser(description="绘制 mAP 学习曲线")
    parser.add_argument("--csv", type=str, required=True, help="summary.csv 路径")
    parser.add_argument("--out", type=str, default="", help="输出目录（默认与 CSV 同目录）")
    parser.add_argument("--title", type=str, default="Stage1 mAP Progress", help="图标题")
    parser.add_argument("--save-thin", action="store_true", help="保存精简版 epoch,mAP,mAP50 CSV")
    args = parser.parse_args()

    csv_path = Path(args.csv).resolve()
    if not csv_path.exists():
        raise FileNotFoundError(f"summary.csv 不存在: {csv_path}")
    out_dir = Path(args.out).resolve() if args.out else csv_path.parent

    epochs, maps, map50s = read_summary(csv_path)
    if not epochs:
        print("[warn] 没有解析到任何 epoch 数据，是否 summary.csv 为空或文件名无 epochXXXX 格式？")
        return
    plot_curve(epochs, maps, map50s, out_dir, args.title, args.save_thin)


if __name__ == "__main__":
    main()
