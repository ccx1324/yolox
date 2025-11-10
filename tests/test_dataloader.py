import torch
from PIL import Image
import numpy as np
import pytest

import src.data as data_mod


class DummyDataset:
    """A minimal dataset returning PIL images and a simple target dict.
    Signature matches VOCDataset/COCODataset used by create_dataloader.
    """
    def __init__(self, img_dir, ann_path, transforms=None, **kwargs):
        self._len = 10
        self.transforms = transforms

    def __len__(self):
        return self._len

    def __getitem__(self, idx):
        # return a simple gray PIL image and one box + label
        img = Image.fromarray(np.ones((640, 640, 3), dtype=np.uint8) * 128)
        boxes = torch.tensor([[50.0, 60.0, 200.0, 220.0]], dtype=torch.float32)  # xyxy
        labels = torch.tensor([1], dtype=torch.int64)
        conf = torch.ones(1, dtype=torch.float32)
        target = {"boxes": boxes, "labels": labels, "cls_confidence": conf}
        return img, target


def _patch_datasets(monkeypatch):
    # Replace VOCDataset and COCODataset in the factory module with DummyDataset
    monkeypatch.setattr(data_mod, "VOCDataset", DummyDataset)
    monkeypatch.setattr(data_mod, "COCODataset", DummyDataset)


def _check_batch(batch, batch_size):
    images, targets = batch
    assert isinstance(images, torch.Tensor)
    assert images.shape[0] == batch_size
    assert images.dim() == 4  # (B, C, H, W)

    # 支持两种 targets 格式：
    # 1) list[dict] - 旧格式：每个元素是一个 dict，包含 'boxes','labels' 等
    # 2) Tensor[B, max_gt, 5] - 新的 PaddedCollateDataloader 格式，第一列为 label，后四列为 box
    if isinstance(targets, list):
        assert len(targets) == batch_size
        for t in targets:
            assert isinstance(t, dict)
            assert "boxes" in t and "labels" in t and "cls_confidence" in t
            assert isinstance(t["boxes"], torch.Tensor)
    elif isinstance(targets, torch.Tensor):
        # (B, max_gt, 5)
        assert targets.dim() == 3
        assert targets.shape[0] == batch_size
        assert targets.shape[2] == 5
        # labels stored in [:, :, 0]
        assert targets.dtype in (torch.float32, torch.float64)
    else:
        raise AssertionError(f"Unexpected targets type: {type(targets)}")


@pytest.mark.parametrize("use_mosaic,use_mixup", [(False, False), (True, True)])
def test_create_dataloader_basic(monkeypatch, use_mosaic, use_mixup):
    """Verify that create_dataloader returns an iterable dataloader and a single batch has expected structure.
    We monkeypatch VOCDataset/COCODataset to a DummyDataset so no external files are needed.
    """
    _patch_datasets(monkeypatch)

    dl = data_mod.create_dataloader(
        dataset_type="voc",
        img_dir="/tmp",
        ann_path="/tmp/ann",
        batch_size=2,
        shuffle=False,
        num_workers=0,
        use_mosaic=use_mosaic,
        mosaic_size=(640, 640),
        use_mixup=use_mixup,
        mixup_alpha=1.0,
    )

    it = iter(dl)
    batch = next(it)
    _check_batch(batch, batch_size=2)
import os
import sys
import json
import glob
import shutil
import pytest
import torch
from PIL import Image

# Ensure project root is on sys.path so imports like `src.data.dataloading` work
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.data.dataloading import COCODataset, VOCDataset
from src.data.data_loader import VOCDataloader, COCODataloader
from src.data.data_augment import ComposeTransforms, ToTensorTransform


COCO_ROOT = r"F:\Imgdata\COCO"
VOC_ROOT = r"F:\Imgdata\VOC\VOCdevkit\VOC2012"


def _find_coco_ann(root):
    # common locations
    candidates = [os.path.join(root, 'annotations'), root]
    for c in candidates:
        if os.path.isdir(c):
            for p in glob.glob(os.path.join(c, '*.json')):
                return p
    return None


def _find_coco_img_dir(root):
    candidates = [os.path.join(root, 'images'), os.path.join(root, 'train2017'), os.path.join(root, 'val2017'), root]
    for c in candidates:
        if os.path.isdir(c):
            return c
    return None


def test_coco_dataset_and_dataloader_basic():
    ann = _find_coco_ann(COCO_ROOT)
    img_dir = _find_coco_img_dir(COCO_ROOT)
    if not ann or not img_dir:
        pytest.skip(f"COCO dataset not found under {COCO_ROOT} (need annotations .json and images dir)")

    # Read JSON first and ensure it is standard COCO format
    with open(ann, 'r', encoding='utf-8') as f:
        coco_json = json.load(f)
    if 'images' not in coco_json or 'annotations' not in coco_json:
        pytest.skip(f"COCO annotation {ann} does not contain 'images'/'annotations' keys")
    if 'categories' not in coco_json:
        # some exports omit categories; skip rather than attempting to guess mapping
        pytest.skip(f"COCO annotation {ann} missing 'categories' key; not standard COCO format")

    try:
        ds = COCODataset(img_dir=img_dir, ann_path=ann)
    except KeyError as e:
        pytest.skip(f"COCO annotation {ann} has unexpected format (missing key): {e}")
    assert len(ds) > 0, "COCO dataset length should be > 0"

    # get one sample from dataset
    img, target = ds[0]
    assert isinstance(img, Image.Image), "image from dataset should be a PIL.Image"
    assert img.mode == 'RGB'
    assert isinstance(target, dict)
    assert 'boxes' in target and 'labels' in target
    assert isinstance(target['boxes'], torch.Tensor)
    assert isinstance(target['labels'], torch.Tensor)

    # dataloader
    dl = COCODataloader(dataset=ds, batch_size=1, shuffle=False, num_workers=0)
    it = iter(dl)
    images, targets = next(it)
    assert isinstance(images, torch.Tensor)
    # images should be a batched tensor: (B, C, H, W)
    assert images.ndim == 4 and images.shape[1] == 3
    # targets may be list[dict] (legacy) or a padded Tensor (B, max_gt, 5)
    if isinstance(targets, list):
        assert len(targets) == 1
    else:
        assert isinstance(targets, torch.Tensor)
        assert targets.dim() == 3 and targets.shape[0] == 1 and targets.shape[2] == 5


VOC_CLASS_NAMES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat",
    "chair", "cow", "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor"
]


def test_voc_dataset_and_dataloader_basic(tmp_path):
    # check VOC structure
    jpeg_dir = os.path.join(VOC_ROOT, 'JPEGImages')
    ann_dir = os.path.join(VOC_ROOT, 'Annotations')
    if not os.path.isdir(jpeg_dir) or not os.path.isdir(ann_dir):
        pytest.skip(f"VOC dataset not found under {VOC_ROOT} (need JPEGImages and Annotations)")

    # Find images that have a corresponding annotation
    image_paths = glob.glob(os.path.join(jpeg_dir, '*.jpg'))
    valid_image_names = []
    for img_path in image_paths[:20]: # Check first 20 images
        img_name_no_ext = os.path.splitext(os.path.basename(img_path))[0]
        if os.path.exists(os.path.join(ann_dir, f"{img_name_no_ext}.xml")):
            valid_image_names.append(img_name_no_ext)

    if not valid_image_names:
        pytest.skip(f"No matching annotations found in {ann_dir} for images in {jpeg_dir}")

        # Create a temporary annotation list file (like train.txt)
        ann_list_path = tmp_path / "voc_list.txt"
        with open(ann_list_path, 'w', encoding='utf-8') as f:
            for name in valid_image_names[:5]: # Use up to 5 valid images for the test
                f.write(name + '\n')

        # 定义变换，确保输出为 Tensor
        transforms = ComposeTransforms([
            ToTensorTransform()
        ])

        ds = VOCDataset(
            img_dir=jpeg_dir,
            ann_path=str(ann_list_path),
            ann_dir=ann_dir,
            class_names=VOC_CLASS_NAMES,
            transforms=transforms # 应用变换
        )
        assert len(ds) > 0        # 验证数据集本身返回的是 Tensor
        img, target = ds[0]
        assert isinstance(img, torch.Tensor)
        assert isinstance(target, dict)
        assert 'boxes' in target and 'labels' in target
        assert img.dtype == torch.float32
        assert img.max() <= 1.0

    
        # Dataloader 现在可以正确处理 Tensor
        dl = VOCDataloader(dataset=ds, batch_size=1, shuffle=False, num_workers=0)
        it = iter(dl)
        images, targets = next(it)
        assert isinstance(images, torch.Tensor)
        # Expect batched tensor: (B, C, H, W) with B==1 here
        assert images.ndim == 4 and images.shape[0] == 1 and images.shape[1] == 3
        # targets may be list[dict] (legacy) or a padded Tensor (B, max_gt, 5)
        if isinstance(targets, list):
            assert len(targets) == 1
        else:
            assert isinstance(targets, torch.Tensor)
            assert targets.dim() == 3 and targets.shape[0] == 1 and targets.shape[2] == 5
