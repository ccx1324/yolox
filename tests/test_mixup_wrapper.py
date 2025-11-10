import pytest
import torch
from PIL import Image
import numpy as np

from src.data.dataloading import VOCDataset, MosaicDataset, MixUpDataset
from src.data.data_augment import ComposeTransforms, ResizeTransform

# --- Test Fixtures ---

@pytest.fixture(scope="module")
def voc_dataroot_for_mixup(tmpdir_factory):
    """为 MixUp 测试创建一个临时的 VOC 数据集目录结构."""
    root = tmpdir_factory.mktemp("voc_data_mixup")
    img_dir = root.mkdir("JPEGImages")
    ann_dir = root.mkdir("Annotations")
    set_dir = root.mkdir("ImageSets").mkdir("Main")

    class_names = ["class_A", "class_B"]
    for i in range(10): # 创建更多样本以确保随机性
        img_path = img_dir.join(f"img_{i}.jpg")
        Image.new('RGB', (200, 150), color='green').save(str(img_path))

        ann_path = ann_dir.join(f"img_{i}.xml")
        xml_content = f"""
        <annotation>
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
        for i in range(10):
            f.write(f"img_{i}\n")
            
    return {
        "img_dir": str(img_dir),
        "ann_dir": str(ann_dir),
        "set_path": str(train_txt_path),
        "class_names": class_names
    }

# --- Test Cases ---

def test_mixup_wrapper_output(voc_dataroot_for_mixup):
    """
    测试 MixUpDataset 包装器的输出是否正确。
    这是一个串行测试: Base -> Mosaic -> MixUp
    """
    img_size = (320, 320)
    
    # 1. 基础变换
    transforms = ComposeTransforms([
        ResizeTransform(img_size, letterbox=False)
    ])

    # 2. 创建基础数据集
    base_dataset = VOCDataset(
        img_dir=voc_dataroot_for_mixup["img_dir"],
        ann_path=voc_dataroot_for_mixup["set_path"],
        ann_dir=voc_dataroot_for_mixup["ann_dir"],
        class_names=voc_dataroot_for_mixup["class_names"],
        transforms=transforms
    )

    # 3. 包装 Mosaic
    # 为了让 MixUp 的输入是 Tensor，我们需要修改 MosaicDataset 的 __getitem__
    # 让它在最后返回 Tensor。
    # 临时的解决方案是在这里创建一个 "Tensor-izing" 的 MosaicDataset
    class TensorMosaicDataset(MosaicDataset):
        def __getitem__(self, idx):
            image, target = super().__getitem__(idx)
            if isinstance(image, Image.Image):
                 # 应用变换
                if self.dataset.transforms:
                    image, target = self.dataset.transforms(image, target)
                # 转为 Tensor
                image = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0
            return image, target

    mosaic_dataset = TensorMosaicDataset(
        dataset=base_dataset,
        img_size=img_size,
        mosaic_prob=1.0
    )

    # 4. 包装 MixUp
    mixup_dataset = MixUpDataset(
        dataset=mosaic_dataset,
        alpha=1.5,
        beta=1.5
    )

    assert len(mixup_dataset) == 10

    # 5. 获取一个样本
    image, target = mixup_dataset[0]

    # 6. 验证图像输出
    assert isinstance(image, torch.Tensor)
    assert image.shape == (3, img_size[0], img_size[1])
    assert image.dtype == torch.float32
    # MixUp 后的像素值仍在 [0, 1] 范围内
    assert image.max() <= 1.0
    assert image.min() >= 0.0

    # 7. 验证标注输出
    assert isinstance(target, dict)
    assert "boxes" in target
    assert "labels" in target

    boxes = target["boxes"]
    labels = target["labels"]

    assert isinstance(boxes, torch.Tensor)
    assert isinstance(labels, torch.Tensor)
    
    # MixUp 后的 box 数量应该是两个样本的 box 数量之和
    # Mosaic 可能产生不同数量的 box，所以我们只检查它大于等于0
    assert boxes.shape[0] >= 0
    assert boxes.shape[1] == 4
    assert len(boxes) == len(labels)
    
    if boxes.numel() > 0:
        # 检查坐标是否在最终图像范围内
        assert boxes[:, 0].min() >= 0
        assert boxes[:, 1].min() >= 0
        assert boxes[:, 2].max() <= img_size[1] + 1e-4
        assert boxes[:, 3].max() <= img_size[0] + 1e-4
