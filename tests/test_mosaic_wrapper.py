import pytest
import torch
import numpy as np
from PIL import Image

from src.data.dataloading import VOCDataset, MosaicDataset
from src.data.data_augment import ComposeTransforms, ResizeTransform

# --- Test Fixtures ---

@pytest.fixture(scope="module")
def voc_dataroot(tmpdir_factory):
    """创建一个临时的VOC数据集目录结构."""
    root = tmpdir_factory.mktemp("voc_data_wrapper")
    img_dir = root.mkdir("JPEGImages")
    ann_dir = root.mkdir("Annotations")
    set_dir = root.mkdir("ImageSets").mkdir("Main")

    class_names = ["cat", "dog"]
    for i in range(5):
        img_path = img_dir.join(f"img_{i}.jpg")
        # 使用不同的尺寸以更好地测试缩放
        Image.new('RGB', ((i % 2 + 1) * 200, (i % 2 + 1) * 150), color='blue').save(str(img_path))

        ann_path = ann_dir.join(f"img_{i}.xml")
        xml_content = f"""
        <annotation>
            <size>
                <width>{(i % 2 + 1) * 200}</width>
                <height>{(i % 2 + 1) * 150}</height>
            </size>
            <object>
                <name>{class_names[i % 2]}</name>
                <bndbox>
                    <xmin>{10 + i}</xmin>
                    <ymin>{20 + i}</ymin>
                    <xmax>{50 + i}</xmax>
                    <ymax>{60 + i}</ymax>
                </bndbox>
            </object>
        </annotation>
        """
        with open(str(ann_path), "w") as f:
            f.write(xml_content)

    train_txt_path = set_dir.join("train.txt")
    with open(str(train_txt_path), "w") as f:
        for i in range(5):
            f.write(f"img_{i}\n")
            
    return {
        "img_dir": str(img_dir),
        "ann_dir": str(ann_dir),
        "set_path": str(train_txt_path),
        "class_names": class_names
    }

# --- Test Cases ---

def test_mosaic_wrapper_output(voc_dataroot):
    """
    测试 MosaicDataset 包装器的输出是否正确 (PIL Image).
    """
    img_size = (320, 320)
    
    # 1. 创建基础数据集，不包含任何变换
    base_dataset = VOCDataset(
        img_dir=voc_dataroot["img_dir"],
        ann_path=voc_dataroot["set_path"],
        ann_dir=voc_dataroot["ann_dir"],
        class_names=voc_dataroot["class_names"],
        transforms=None
    )

    # 2. 用 MosaicDataset 包装基础数据集
    mosaic_dataset = MosaicDataset(
        dataset=base_dataset,
        img_size=img_size,
        mosaic_prob=1.0  # 强制使用 Mosaic
    )

    assert len(mosaic_dataset) == 5

    # 3. 获取一个样本
    image, target = mosaic_dataset[0]

    # 4. 验证图像输出
    assert isinstance(image, Image.Image)
    # Mosaic 输出的尺寸应为目标尺寸
    assert image.size == (img_size[1], img_size[0]) # PIL size is (w, h)

    # 5. 验证标注输出
    assert isinstance(target, dict)
    assert "boxes" in target
    assert "labels" in target

    boxes = target["boxes"]
    labels = target["labels"]

    assert isinstance(boxes, torch.Tensor)
    assert isinstance(labels, torch.Tensor)
    
    if boxes.numel() > 0:
        assert boxes.shape[1] == 4
        assert len(boxes) == len(labels)
        
        # 检查坐标是否在最终图像范围内 [0, img_size]
        assert boxes[:, 0].min() >= 0
        assert boxes[:, 1].min() >= 0
        assert boxes[:, 2].max() <= img_size[1] + 1e-4 # xmax <= width
        assert boxes[:, 3].max() <= img_size[0] + 1e-4 # ymax <= height

        # 检查 xmin < xmax, ymin < ymax
        assert torch.all(boxes[:, 0] <= boxes[:, 2])
        assert torch.all(boxes[:, 1] <= boxes[:, 3])

def test_mosaic_wrapper_no_mosaic_passthrough(voc_dataroot):
    """
    测试当 mosaic_prob=0.0 时，包装器是否能正确传递原始数据 (PIL Image)。
    """
    img_size = (416, 416)
    
    # 基础数据集不应用任何变换
    base_dataset = VOCDataset(
        img_dir=voc_dataroot["img_dir"],
        ann_path=voc_dataroot["set_path"],
        ann_dir=voc_dataroot["ann_dir"],
        class_names=voc_dataroot["class_names"],
        transforms=None
    )
    
    # 包装，但概率为0
    mosaic_dataset = MosaicDataset(
        dataset=base_dataset,
        img_size=img_size,
        mosaic_prob=0.0
    )

    # 获取一个样本
    image, target = mosaic_dataset[0]

    # 验证输出是否与直接从 base_dataset 获取的结果一致
    # 此时不应该有任何变换
    base_image, base_target = base_dataset[0]
    
    assert isinstance(image, Image.Image)
    assert image.size == base_image.size # 原始尺寸 (200, 150)
    assert torch.allclose(target["boxes"], base_target["boxes"])


def test_full_pipeline_with_all_transforms(voc_dataroot):
    """
    测试包含几何变换, ToTensor, 和 MixUp 的完整流程。
    """
    from src.data.data_augment import ToTensorTransform
    from src.data.dataloading import MixUpDataset

    img_size = (416, 416)

    # 1. 基础数据集
    base_dataset = VOCDataset(
        img_dir=voc_dataroot["img_dir"],
        ann_path=voc_dataroot["set_path"],
        ann_dir=voc_dataroot["ann_dir"],
        class_names=voc_dataroot["class_names"],
        transforms=None
    )

    # 2. Mosaic 包装
    mosaic_dataset = MosaicDataset(base_dataset, img_size=img_size, mosaic_prob=0.0) # test passthrough

    # 3. 应用所有变换
    transforms = ComposeTransforms([
        ResizeTransform(img_size, letterbox=True),
        ToTensorTransform() # 在这里转换为Tensor
    ])
    
    # 假设有一个通用的 TransformDataset 包装器
    class TransformDataset(torch.utils.data.Dataset):
        def __init__(self, dataset, transforms):
            self.dataset = dataset
            self.transforms = transforms
        def __len__(self):
            return len(self.dataset)
        def __getitem__(self, idx):
            img, tgt = self.dataset[idx]
            return self.transforms(img, tgt)

    transformed_dataset = TransformDataset(mosaic_dataset, transforms)

    # 4. MixUp 包装
    mixup_dataset = MixUpDataset(transformed_dataset, alpha=1.0, beta=1.0)

    # 获取一个样本
    image, target = mixup_dataset[0]

    # 验证最终输出
    assert isinstance(image, torch.Tensor)
    assert image.shape == (3, img_size[0], img_size[1])
    assert image.dtype == torch.float32
    assert image.max() <= 1.0
    assert image.min() >= 0.0
    assert "boxes" in target and "labels" in target
    # MixUp 会合并两个样本的 box
    assert target["boxes"].shape[0] >= 1

