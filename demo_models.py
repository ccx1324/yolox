import argparse
import torch
from src.models import create_yolox_model

def main():
    parser = argparse.ArgumentParser("YOLOX Model Demo")
    parser.add_argument("--model", type=str, default="yolox-s", help="Model name, e.g., yolox-s, yolox-m")
    parser.add_argument("--input_size", type=int, default=640, help="Input image size")
    parser.add_argument("--num_classes", type=int, default=80, help="Number of classes")
    args = parser.parse_args()

    # 1. 使用工厂函数创建模型
    print(f"Attempting to create model: {args.model}")
    model = create_yolox_model(args.model, num_classes=args.num_classes)
    print("Model created successfully.")
    
    # 2. 打印模型结构
    print("\n--- Model Architecture ---")
    print(model)
    print("--------------------------\n")

    # 3. 创建一个虚拟输入张量
    dummy_input = torch.randn(1, 3, args.input_size, args.input_size)
    print(f"Testing forward pass with a dummy input of shape: {dummy_input.shape}")

    # 4. 将模型设置为评估模式并进行前向传播
    model.eval()
    with torch.no_grad():
        outputs = model(dummy_input)
    
    # 5. 打印输出的形状
    print("\n--- Forward Pass Output ---")
    if isinstance(outputs, list) or isinstance(outputs, tuple):
        print(f"Received {len(outputs)} output tensors (from different FPN levels).")
        for i, out in enumerate(outputs):
            print(f"  - Output {i} shape: {out.shape}")
    elif isinstance(outputs, torch.Tensor):
        print(f"  - Output shape: {outputs.shape}")
    else:
        print(f"Received output of type: {type(outputs)}")
    print("--------------------------\n")
    print("Demo finished successfully.")


if __name__ == "__main__":
    main()
