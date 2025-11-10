import pytest
import torch
from PIL import Image
import os

# 确保项目根目录在 sys.path 中以便导入
import sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.data.dataloading import VOCDataset, MosaicDataset, MixUpDataset
from src.data.data_augment import ComposeTransforms, ResizeTransform, ToTensorTransform
from src.data.data_loader import VOCDataloader

# --- Test Fixtures (与 test_mosaic_wrapper.py 共享类似的结构) ---

@pytest.fixture(scope="module")
def voc_dataroot(tmpdir_factory):
    """创建一个临时的VOC数据集目录结构，用于完整的端到端测试。"""
    root = tmpdir_factory.mktemp("voc_data_pipeline")
    img_dir = root.mkdir("JPEGImages")
    ann_dir = root.mkdir("Annotations")
    set_dir = root.mkdir("ImageSets").mkdir("Main")

    class_names = ["car", "person"]
    # 创建几个不同尺寸的图像
    image_dims = [(200, 150), (300, 400), (500, 500)]
    for i in range(len(image_dims)):
        img_path = img_dir.join(f"img_{i}.jpg")
        Image.new('RGB', image_dims[i], color='red').save(str(img_path))

        ann_path = ann_dir.join(f"img_{i}.xml")
        xml_content = f"""
        <annotation>
            <size>
                <width>{image_dims[i][0]}</width>
                <height>{image_dims[i][1]}</height>
            </size>
            <object>
                <name>{class_names[i % 2]}</name>
                <bndbox>
                    <xmin>{10}</xmin>
                    <ymin>{20}</ymin>
                    <xmax>{50}</xmax>
                    <ymax>{60}</ymax>
                </bndbox>
            </object>
        </annotation>
        """
        with open(str(ann_path), "w") as f:
            f.write(xml_content)

    train_txt_path = set_dir.join("train.txt")
    with open(str(train_txt_path), "w") as f:
        for i in range(len(image_dims)):
            f.write(f"img_{i}\n")
            
    return {
        "img_dir": str(img_dir),
        "ann_dir": str(ann_dir),
        "set_path": str(train_txt_path),
        "class_names": class_names
    }

# --- End-to-End Test Case ---

def test_end_to_end_data_pipeline(voc_dataroot):
    """
    测试从数据加载到批处理的完整流水线。
    流程: VOCDataset -> MosaicDataset -> Transforms (Resize -> ToTensor) -> MixUpDataset -> DataLoader
    """
    img_size = (416, 416)
    batch_size = 2

    # 1. 基础数据集 (纯数据源)
    base_dataset = VOCDataset(
        img_dir=voc_dataroot["img_dir"],
        ann_path=voc_dataroot["set_path"],
        ann_dir=voc_dataroot["ann_dir"],
        class_names=voc_dataroot["class_names"],
        transforms=None  # 基础数据集不应用任何变换
    )
    assert len(base_dataset) == 3
    # 验证它返回 PIL Image
    img, _ = base_dataset[0]
    assert isinstance(img, Image.Image)

    # 2. Mosaic 包装 (几何层)
    # 为了测试确定性，这里关闭 mosaic
    mosaic_dataset = MosaicDataset(base_dataset, img_size=img_size, mosaic_prob=0.0)
    img, _ = mosaic_dataset[0]
    assert isinstance(img, Image.Image)

    # 3. 定义完整的变换流水线
    # 这是整个流程的核心，它定义了数据如何从 PIL Image 演变为最终的 Tensor
    pipeline_transforms = ComposeTransforms([
        ResizeTransform(img_size, letterbox=True), # 在 PIL 上操作
        ToTensorTransform()                       # 转换为 Tensor
    ])

    # 4. 应用变换
    # 创建一个通用的包装器来应用变换
    class TransformDataset(torch.utils.data.Dataset):
        def __init__(self, dataset, transforms):
            self.dataset = dataset
            self.transforms = transforms
        def __len__(self):
            return len(self.dataset)
        def __getitem__(self, idx):
            img, tgt = self.dataset[idx]
            return self.transforms(img, tgt)

    transformed_dataset = TransformDataset(mosaic_dataset, pipeline_transforms)
    img, _ = transformed_dataset[0]
    assert isinstance(img, torch.Tensor) # 验证输出已是 Tensor
    assert img.shape == (3, img_size[0], img_size[1])

    # 5. MixUp 包装 (张量层)
    # MixUp 包装一个输出 Tensor 的数据集
    mixup_dataset = MixUpDataset(transformed_dataset, alpha=1.0, beta=1.0)
    img, target = mixup_dataset[0]
    assert isinstance(img, torch.Tensor)
    # MixUp 混合了两个样本，所以 box 数量可能大于1
    assert target['boxes'].shape[0] >= 1 

    # 6. 数据加载器
    dataloader = VOCDataloader(
        dataset=mixup_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    # 7. 从加载器中获取一个批次并验证
    batch_images, batch_targets = next(iter(dataloader))

    # 验证批次数据的属性
    assert isinstance(batch_images, torch.Tensor)
    assert batch_images.shape == (batch_size, 3, img_size[0], img_size[1])
    assert batch_images.dtype == torch.float32
    assert batch_images.min() >= 0.0
    assert batch_images.max() <= 1.0

    assert isinstance(batch_targets, list)
    assert len(batch_targets) == batch_size
    assert 'boxes' in batch_targets[0]
    assert 'labels' in batch_targets[0]

    print("\\n✅ 端到端数据流水线测试成功！")
