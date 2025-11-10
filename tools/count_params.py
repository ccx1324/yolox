# -*- coding: utf-8 -*-
"""
统计模型参数量的小工具。
用法（PowerShell）：
  python tools\count_params.py --phi s --num-classes 80
"""
import argparse
import sys
from pathlib import Path

def main():
    ROOT = Path(__file__).resolve().parents[1]
    if str(ROOT) not in sys.path:
        sys.path.append(str(ROOT))

    parser = argparse.ArgumentParser()
    parser.add_argument('--phi', type=str, default='s', help="模型尺度：nano|tiny|s|m|l|x")
    parser.add_argument('--num-classes', type=int, default=80)
    args = parser.parse_args()

    from src.models.yolo_head import YOLOBody
    model = YOLOBody(num_classes=args.num_classes, phi=args.phi)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    def human_readable(n: int) -> str:
        if n >= 1e9:
            return f"{n/1e9:.2f}B"
        if n >= 1e6:
            return f"{n/1e6:.2f}M"
        if n >= 1e3:
            return f"{n/1e3:.2f}K"
        return str(n)

    print(f"Model: YOLOBody(phi={args.phi}, num_classes={args.num_classes})")
    print(f"Total params:     {total_params} ({human_readable(total_params)})")
    print(f"Trainable params: {trainable_params} ({human_readable(trainable_params)})")

if __name__ == '__main__':
    main()
