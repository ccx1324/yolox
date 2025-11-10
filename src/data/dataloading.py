import os
import numpy as np
import torch
from torch.utils.data import Dataset
from abc import ABC, abstractmethod
# 导入新创建的工具
from ..utils import boxes
import random
import numpy as np
import torchvision.transforms.functional as F

class MixUpDataset(Dataset):
    """
    一个包装类，对数据集应用 MixUp 数据增强。
    它应该在 Mosaic 和几何变换（如Resize）之后，但在归一化之前应用。
    """
    def __init__(self, dataset, alpha=1.5, beta=1.5):
        """
        :param dataset: 被包装的数据集实例。该数据集应返回 (Tensor, dict) 格式。
        :param alpha: Beta 分布的 alpha 参数。
        :param beta: Beta 分布的 beta 参数。
        """
        self.dataset = dataset
        self.alpha = alpha
        self.beta = beta

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        # 1. 获取当前样本
        img1, target1 = self.dataset[idx]

        # 2. 随机获取另一个样本
        rand_idx = random.randint(0, len(self.dataset) - 1)
        img2, target2 = self.dataset[rand_idx]

        # 3. 生成混合比例
        lam = np.random.beta(self.alpha, self.beta)
        
        # 4. 混合图像
        # 确保两个图像的尺寸一致
        if img1.shape != img2.shape:
             # 如果尺寸不一致，通常是因为 letterbox 导致，选择尺寸较大的作为目标
             # 这是一个简化的处理，理想情况下，输入 MixUp 的图像尺寸应已统一
             h = max(img1.shape[1], img2.shape[1])
             w = max(img1.shape[2], img2.shape[2])
             img1 = F.resize(img1, [h, w])
             img2 = F.resize(img2, [h, w])

        mixed_img = lam * img1 + (1.0 - lam) * img2

        # 5. 合并标注
        # 将两个 target 的 boxes, labels 和 cls_confidence 拼接在一起
        boxes1, labels1, conf1 = target1["boxes"], target1["labels"], target1.get("cls_confidence")
        boxes2, labels2, conf2 = target2["boxes"], target2["labels"], target2.get("cls_confidence")
        
        mixed_boxes = torch.cat((boxes1, boxes2), dim=0)
        mixed_labels = torch.cat((labels1, labels2), dim=0)

        # --- 关键修改：生成混合置信度 ---
        # 原始置信度乘以混合比例
        conf1 *= lam
        conf2 *= (1.0 - lam)
        mixed_confidence = torch.cat((conf1, conf2), dim=0)

        mixed_target = {
            "boxes": mixed_boxes,
            "labels": mixed_labels,
            "cls_confidence": mixed_confidence # <-- 使用新的混合置信度
        }

        return mixed_img, mixed_target


class MosaicDataset(Dataset):
    """
    一个包装类，用于将任何数据集转换为支持 Mosaic 数据增强的数据集。
    """
    def __init__(self, dataset, img_size, mosaic_prob=1.0):
        """
        :param dataset: 被包装的数据集实例 (e.g., VOCDataset, COCODataset).
        :param img_size: Mosaic 输出的目标图像尺寸 (H, W).
        :param mosaic_prob: 执行 Mosaic 的概率 (在此包装类中，通常为1.0，由外部逻辑控制是否使用这个包装器).
        """
        self.dataset = dataset
        self.img_size = img_size
        self.mosaic_prob = mosaic_prob

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        if random.random() < self.mosaic_prob:
            # _load_mosaic 现在返回 PIL Image
            return self._load_mosaic(idx)
        else:
            # 如果不执行mosaic，直接从原数据集中获取。
            # self.dataset[idx] 已经应用了几何变换，返回的是 PIL Image
            return self.dataset[idx]

    def _load_mosaic(self, index):
        """
        创建 Mosaic 图像.
        从被包装的数据集中随机选择另外3张图片，与当前图片拼接成一张大图。
        """
        # 1. 初始化画布
        canvas_size_h, canvas_size_w = self.img_size[0] * 2, self.img_size[1] * 2
        mosaic_img = np.full((canvas_size_h, canvas_size_w, 3), 128, dtype=np.uint8)
        
        # 2. 确定拼接中心
        xc = int(random.uniform(self.img_size[1] * 0.5, self.img_size[1] * 1.5))
        yc = int(random.uniform(self.img_size[0] * 0.5, self.img_size[0] * 1.5))

        # 3. 随机选择4个样本
        indices = [index] + [random.randint(0, len(self.dataset) - 1) for _ in range(3)]
        
        final_boxes = []
        final_labels = []
        final_confidences = []

        # 4. 遍历4个样本并放置到画布上
        for i, idx in enumerate(indices):
            # 直接调用被包装数据集的 __getitem__ 来获取原始图片和标注
            # 注意：这里我们假设被包装的 dataset 返回的是未经 transform 的 PIL Image 和 target
            img, target = self.dataset[idx] # img is PIL.Image
            
            img = np.array(img)
            h, w, _ = img.shape
            
            # 确定放置位置
            if i == 0:  # 左上
                x1a, y1a, x2a, y2a = max(xc - w, 0), max(yc - h, 0), xc, yc
                x1b, y1b, x2b, y2b = w - (x2a - x1a), h - (y2a - y1a), w, h
            elif i == 1:  # 右上
                x1a, y1a, x2a, y2a = xc, max(yc - h, 0), min(xc + w, canvas_size_w), yc
                x1b, y1b, x2b, y2b = 0, h - (y2a - y1a), min(w, x2a - x1a), h
            elif i == 2:  # 左下
                x1a, y1a, x2a, y2a = max(xc - w, 0), yc, xc, min(yc + h, canvas_size_h)
                x1b, y1b, x2b, y2b = w - (x2a - x1a), 0, w, min(h, y2a - y1a)
            else:  # 右下
                x1a, y1a, x2a, y2a = xc, yc, min(xc + w, canvas_size_w), min(yc + h, canvas_size_h)
                x1b, y1b, x2b, y2b = 0, 0, min(w, x2a - x1a), min(h, y2a - y1a)

            mosaic_img[y1a:y2a, x1a:x2a] = img[y1b:y2b, x1b:x2b]
            
            padw = x1a - x1b
            padh = y1a - y1b
            
            boxes_ = target['boxes'].clone()
            if boxes_.numel() > 0:
                boxes_[:, [0, 2]] += padw
                boxes_[:, [1, 3]] += padh
                final_boxes.append(boxes_)
                final_labels.append(target['labels'])
                final_confidences.append(target['cls_confidence'])

        # 5. 拼接和裁剪边界框
        if final_boxes:
            final_boxes = torch.cat(final_boxes, 0)
            final_labels = torch.cat(final_labels, 0)
            final_confidences = torch.cat(final_confidences, 0)
            final_boxes[:, [0, 2]] = final_boxes[:, [0, 2]].clamp(0, canvas_size_w)
            final_boxes[:, [1, 3]] = final_boxes[:, [1, 3]].clamp(0, canvas_size_h)
        else:
            final_boxes = torch.empty(0, 4)
            final_labels = torch.empty(0)
            final_confidences = torch.empty(0)

        # 6. 裁剪最终图像和标注
        final_img = mosaic_img[yc - self.img_size[0] // 2:yc + self.img_size[0] // 2,
                               xc - self.img_size[1] // 2:xc + self.img_size[1] // 2, :]
        
        final_boxes[:, [0, 2]] -= (xc - self.img_size[1] // 2)
        final_boxes[:, [1, 3]] -= (yc - self.img_size[0] // 2)
        
        final_boxes[:, [0, 2]] = final_boxes[:, [0, 2]].clamp(0, self.img_size[1])
        final_boxes[:, [1, 3]] = final_boxes[:, [1, 3]].clamp(0, self.img_size[0])

        # 7. 过滤小框
        valid_idx = (final_boxes[:, 2] - final_boxes[:, 0] > 1) & (final_boxes[:, 3] - final_boxes[:, 1] > 1)
        
        final_target = {
            "boxes": final_boxes[valid_idx],
            "labels": final_labels[valid_idx],
            "cls_confidence": final_confidences[valid_idx]
        }
        
        # 8. 返回 PIL Image 和 target
        from PIL import Image
        final_img_pil = Image.fromarray(final_img)
        
        # Mosaic 自身不应用变换，变换将在外部的 ComposeTransforms 中统一应用
        return final_img_pil, final_target


class BaseDataset(ABC, Dataset):
    def __init__(self, img_dir, ann_path, transforms=None):
        self.img_dir = img_dir
        self.ann_path = ann_path
        self.transforms = transforms
        self.images, self.annotations = self._load_items()

    @abstractmethod
    def _load_items(self):
        """加载图片路径和标注信息"""
        pass

    @abstractmethod
    def _parse_annotation(self, idx):
        """解析单张图片的标注，返回boxes, labels等"""
        pass

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        # 修改：让 _load_image 返回 PIL Image
        image = self._load_image(img_path)
        target = self._parse_annotation(idx)
        
        # 注意：这里的 transform 将在 Mosaic 之后应用
        # 或者在 MixUpDataset 包装器中被调用
        if self.transforms:
            image, target = self.transforms(image, target)
            
        return image, target

    def _load_image(self, img_path):
        from PIL import Image
        try:
            image = Image.open(img_path).convert("RGB")
            return image
        except (IOError, FileNotFoundError):
            print(f"Warning: Could not load image {img_path}. Returning a placeholder.")
            return Image.new('RGB', (640, 640), (128, 128, 128))

class VOCDataset(BaseDataset):
    def __init__(self, img_dir, ann_path, ann_dir, class_names, transforms=None):
        """
        VOC 数据集.
        :param img_dir: 图片根目录 (e.g., '.../VOC2012/JPEGImages').
        :param ann_path: 包含图片文件名的文本文件路径 (e.g., '.../VOC2012/ImageSets/Main/train.txt').
        :param ann_dir: 标注文件根目录 (e.g., '.../VOC2012/Annotations').
        :param class_names: 类别名称列表.
        :param transforms: 数据增强.
        """
        self.ann_dir = ann_dir
        self.class_names = class_names
        self.class_to_idx_map = {name: i for i, name in enumerate(class_names)}
        super().__init__(img_dir, ann_path, transforms)

    def _load_items(self):
        # ann_path 是一个文本文件，每行是一个不带后缀的文件名
        with open(self.ann_path, 'r') as f:
            img_filenames = [line.strip() for line in f]
        
        images = [os.path.join(self.img_dir, f"{name}.jpg") for name in img_filenames]
        annotations = [os.path.join(self.ann_dir, f"{name}.xml") for name in img_filenames]
        return images, annotations

    def _parse_annotation(self, idx):
        import xml.etree.ElementTree as ET
        ann_file = self.annotations[idx]
        try:
            tree = ET.parse(ann_file)
        except (ET.ParseError, FileNotFoundError):
            print(f"Warning: Could not parse or find annotation {ann_file}. Returning empty target.")
            return {"boxes": torch.empty(0, 4), "labels": torch.empty(0, dtype=torch.int64)}

        root = tree.getroot()
        boxes, labels = [], []
        for obj in root.findall('object'):
            name = obj.find('name').text
            # 跳过不在 class_names 列表中的对象
            if name not in self.class_to_idx_map:
                continue
            
            label = self.class_to_idx_map[name]
            
            bndbox = obj.find('bndbox')
            box = [
                float(bndbox.find('xmin').text),
                float(bndbox.find('ymin').text),
                float(bndbox.find('xmax').text),
                float(bndbox.find('ymax').text)
            ]
            boxes.append(box)
            labels.append(label)
        
        num_objects = len(boxes)
        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32) if num_objects > 0 else torch.empty(0, 4),
            "labels": torch.tensor(labels, dtype=torch.int64) if num_objects > 0 else torch.empty(0, dtype=torch.int64),
            "cls_confidence": torch.ones(num_objects, dtype=torch.float32) # <-- 新增：默认置信度为1.0
        }
        return target


class COCODataset(BaseDataset):
    def __init__(
        self,
        data_dir=None,
        name=None,
        img_dir=None,
        ann_path=None,
        img_size=(640, 640),
        transforms=None,
        **kwargs,
    ):
        """
        COCO dataset constructor.
        支持两种初始化方式，保持向后兼容：
        1) 传统方式：显式传入 img_dir 与 ann_path
        2) 现代方式：传入 data_dir 与 name（如 'train2017'/'val2017'），内部自动拼接路径

        Args:
            data_dir (str|None): COCO 数据集根目录（包含 annotations/ 与 train2017/ 等）
            name (str|None): 如 'train2017' 或 'val2017'
            img_dir (str|None): 直接指定图片目录（传统方式）
            ann_path (str|None): 直接指定标注文件路径（传统方式）
            img_size (tuple): (height, width)
            transforms (callable): 变换函数
        """
        # 允许两种传参风格
        if img_dir is not None and ann_path is not None:
            final_img_dir = img_dir
            final_ann_path = ann_path
        else:
            # 使用 data_dir + name 组合
            if data_dir is None:
                raise ValueError("COCODataset 初始化需要 (img_dir, ann_path) 或 (data_dir, name) 之一。缺少 data_dir。")
            if not name:
                name = "train2017"
            final_img_dir = os.path.join(data_dir, name)
            final_ann_path = os.path.join(data_dir, "annotations", f"instances_{name}.json")

        # 保存自身属性
        self.img_size = img_size

        # 调用父类构造
        super().__init__(img_dir=final_img_dir, ann_path=final_ann_path, transforms=transforms)

    def _load_items(self):
        import json
        with open(self.ann_path, 'r') as f:
            coco_data = json.load(f)

        # 1. 建立类别映射
        categories = coco_data['categories']
        self.cat_ids = sorted([cat['id'] for cat in categories])
        self.cat2label = {cat_id: i for i, cat_id in enumerate(self.cat_ids)}
        # 额外：保存按 label 索引排序好的类别名称，便于可视化
        id2name = {cat['id']: cat.get('name', str(cat['id'])) for cat in categories}
        self.class_names = [id2name[cat_id] for cat_id in self.cat_ids]
        
        # 2. 一次性遍历图片信息
        all_img_ids = {img['id'] for img in coco_data['images']}
        self.img_info = {img['id']: img for img in coco_data['images']}

        # 3.【优化】只遍历一次标注，同时构建 ann_map 和收集有标注的图片ID
        self.ann_map = {}
        annotated_img_ids = set()
        for ann in coco_data['annotations']:
            img_id = ann['image_id']
            if img_id in all_img_ids:
                if img_id not in self.ann_map:
                    self.ann_map[img_id] = []
                self.ann_map[img_id].append(ann)
                annotated_img_ids.add(img_id)
        
        # 4. 生成最终的有效图片列表和索引
        valid_img_ids = sorted(list(annotated_img_ids))
        self.images = [os.path.join(self.img_dir, self.img_info[img_id]['file_name']) for img_id in valid_img_ids]
        self.idx_to_img_id = valid_img_ids
        
        # 将 self.annotations 指向优化后的 ann_map
        return self.images, self.ann_map

    def _parse_annotation(self, idx):
        # 高效查找：直接通过列表索引获取 image_id
        img_id = self.idx_to_img_id[idx]
        anns = self.annotations.get(img_id, [])
        
        raw_boxes, labels = [], []
        for ann in anns:
            if ann.get('iscrowd', 0) or ann['bbox'][2] < 1 or ann['bbox'][3] < 1:
                continue
            
            raw_boxes.append(ann['bbox'])
            labels.append(self.cat2label[ann['category_id']])
        
        num_objects = len(raw_boxes)
        boxes_tensor = torch.tensor(raw_boxes, dtype=torch.float32) if num_objects > 0 else torch.empty(0, 4)
        
        target = {
            "boxes": boxes.xywh_to_xyxy(boxes_tensor),
            "labels": torch.tensor(labels, dtype=torch.int64) if num_objects > 0 else torch.empty(0, dtype=torch.int64),
            "cls_confidence": torch.ones(num_objects, dtype=torch.float32)
        }
        return target