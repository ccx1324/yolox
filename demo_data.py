import os
import json
import argparse
import torch
from pathlib import Path

from src.data import create_dataloader
from src.utils.show import Visualizer
from src.utils.config_loader import get_data_config

# PASCAL VOC 类别列表 (20 类)
VOC_CLASSES = [
    'aeroplane', 'bicycle', 'bird', 'boat', 'bottle',
    'bus', 'car', 'cat', 'chair', 'cow',
    'diningtable', 'dog', 'horse', 'motorbike', 'person',
    'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor'
]



def load_coco_classnames(coco_ann_path):
    """从 COCO 标注文件中读取类别名列表。"""
    if not os.path.exists(coco_ann_path):
        raise FileNotFoundError(f"COCO annotation file not found: {coco_ann_path}")
    with open(coco_ann_path, 'r', encoding='utf-8') as f:
        coco = json.load(f)
    if 'categories' in coco:
        # categories 通常是字典列表，包含 id 和 name
        cats = sorted(coco['categories'], key=lambda x: x['id'])
        names = [c['name'] for c in cats]
        return names
    raise RuntimeError('Invalid COCO annotation file: no categories')


def visualize_batch_from_dataloader(dataloader, visualizer, save_dir=None, max_show=4):
    """从 dataloader 获取一个 batch，并用 Visualizer 可视化每张图像的 GT boxes。

    该函数现在支持 dataloader 返回 (images, targets) 的形式，
    其中 images 是 Tensor (B, C, H, W)，targets 是 Tensor (B, M, 5)，
    每个 target 的格式为 (cls, cx, cy, w, h)。
    """
    it = iter(dataloader)
    images, targets = next(it)

    # images: Tensor (B,C,H,W)
    batch_size = images.shape[0]
    n_show = min(batch_size, max_show)

    os.makedirs(save_dir, exist_ok=True) if save_dir else None

    for i in range(n_show):
        img = images[i]
        # 反归一化图像以便可视化
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        img = img * std + mean
        img = torch.clamp(img, 0, 1)

        # 从 padded tensor 中提取有效的 GT
        target_tensor = targets[i] # Shape: [M, 5]
        valid_mask = target_tensor[:, 0] != -1
        
        if not valid_mask.any():
            print(f"Image {i}: no boxes, skipping visualization")
            continue
            
        valid_targets = target_tensor[valid_mask]
        labels = valid_targets[:, 0]
        # 坐标已经是 cx, cy, w, h 格式
        boxes_cxcywh = valid_targets[:, 1:]

        # 将 cxcywh 转换为 xyxy
        cx = boxes_cxcywh[:, 0]
        cy = boxes_cxcywh[:, 1]
        bw = boxes_cxcywh[:, 2]
        bh = boxes_cxcywh[:, 3]
        xmin = cx - bw / 2.0
        ymin = cy - bh / 2.0
        xmax = cx + bw / 2.0
        ymax = cy + bh / 2.0
        boxes_xyxy = torch.stack([xmin, ymin, xmax, ymax], dim=1)

        # 若坐标被归一化到 [0,1]，按 image 尺寸还原到像素坐标
        if boxes_xyxy.max() <= 1.0:
            h, w = img.shape[1:]
            boxes_xyxy = boxes_xyxy.clone()
            boxes_xyxy[:, [0, 2]] *= w
            boxes_xyxy[:, [1, 3]] *= h

        # 将坐标裁剪到图像范围并修正反向坐标 (xmin<=xmax, ymin<=ymax)
        h, w = img.shape[1:]
        boxes_xyxy[:, [0, 2]] = boxes_xyxy[:, [0, 2]].clamp(0, w)
        boxes_xyxy[:, [1, 3]] = boxes_xyxy[:, [1, 3]].clamp(0, h)

        # 如果有反向坐标（xmin > xmax 或 ymin > ymax），交换它们
        x_min = torch.min(boxes_xyxy[:, 0], boxes_xyxy[:, 2])
        x_max = torch.max(boxes_xyxy[:, 0], boxes_xyxy[:, 2])
        y_min = torch.min(boxes_xyxy[:, 1], boxes_xyxy[:, 3])
        y_max = torch.max(boxes_xyxy[:, 1], boxes_xyxy[:, 3])
        boxes_xyxy = torch.stack([x_min, y_min, x_max, y_max], dim=1)

        # 丢弃非常小或无效的框
        valid = (boxes_xyxy[:, 2] - boxes_xyxy[:, 0] > 1) & (boxes_xyxy[:, 3] - boxes_xyxy[:, 1] > 1)
        boxes_xyxy = boxes_xyxy[valid]
        labels = labels[valid]

        if boxes_xyxy.numel() == 0:
            print(f"Image {i}: no valid boxes after conversion/clamp, skipping")
            continue

        cls_col = labels.float().unsqueeze(1)
        # 拼接成 visualizer 需要的 [cls, x1, y1, x2, y2] 格式
        formatted = torch.cat([cls_col, boxes_xyxy], dim=1)
        save_path = None
        if save_dir:
            save_path = os.path.join(save_dir, f"sample_{i}.jpg")
        visualizer.show_image_with_targets(img, formatted, save_path)
        print(f"Saved/Shown image {i} -> {save_path or 'display'}")


def main():
    # 1. 加载中央配置
    data_cfg = get_data_config().get('DATASETS', {})
    coco_cfg = data_cfg.get('COCO', {})
    voc_cfg = data_cfg.get('VOC', {})

    # 2. 设置命令行参数，默认值来自配置文件
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['coco', 'voc'], default='coco')
    parser.add_argument('--coco_root', default=coco_cfg.get('ROOT'))
    parser.add_argument('--voc_root', default=voc_cfg.get('ROOT'))
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--use_mosaic', action='store_true')
    parser.add_argument('--use_mixup', action='store_true')
    parser.add_argument('--use_color_augment', action='store_true', help="Enable random HSV color augmentation.")
    parser.add_argument('--save_dir', default=None, help="Directory to save visualized images.")
    args = parser.parse_args()

    if args.dataset == 'coco':
        if not args.coco_root:
            raise ValueError("COCO root path is not specified in config or command line.")
        
        # 3. 从配置和根路径构建完整路径
        coco_img_dir = os.path.join(args.coco_root, coco_cfg.get('TRAIN_IMG_DIR_NAME', 'train2017'))
        coco_ann = os.path.join(args.coco_root, coco_cfg.get('TRAIN_ANN_FILE_NAME', 'annotations/instances_train2017.json'))
        
        print('Loading COCO class names from', coco_ann)
        class_names = load_coco_classnames(coco_ann)

        dl = create_dataloader(
            dataset_type='coco',
            data_dir=args.coco_root,
            name='train2017',
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
            use_mosaic=args.use_mosaic,
            use_mixup=args.use_mixup,
            use_color_augment=args.use_color_augment,
            mosaic_size=(640, 640),
            use_padded_collate=True, # 使用新的 padded collate
        )

    else: # voc
        if not args.voc_root:
            raise ValueError("VOC root path is not specified in config or command line.")

        # 从配置和根路径构建完整路径
        voc_img_dir = os.path.join(args.voc_root, voc_cfg.get('IMG_DIR_NAME', 'JPEGImages'))
        ann_path = os.path.join(args.voc_root, voc_cfg.get('TRAIN_ANN_FILE_NAME', 'ImageSets/Main/train.txt'))
        ann_dir = os.path.join(args.voc_root, voc_cfg.get('ANN_DIR_NAME', 'Annotations'))
        class_names = VOC_CLASSES

        dl = create_dataloader(
            dataset_type='voc',
            img_dir=voc_img_dir,
            ann_path=ann_path,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
            use_mosaic=args.use_mosaic,
            use_mixup=args.use_mixup,
            use_color_augment=args.use_color_augment,
            mosaic_size=(640, 640),
            ann_dir=ann_dir,
            class_names=class_names,
        )

    vis = Visualizer(class_names)
    visualize_batch_from_dataloader(dl, vis, save_dir=args.save_dir, max_show=4)


if __name__ == '__main__':
    main()
