from .data_augment import (
    ComposeTransforms,
    ResizeTransform,
    RandomFlipTransform,
    RandomHSVTransform,
    ToTensorTransform,
    NormalizeTransform,
    BGR2RGBTransform,
    BoxFormatTransform,
)
from .dataloading import (
    VOCDataset,
    COCODataset,
    MosaicDataset,
    MixUpDataset,
)
from .data_loader import BaseDataloader, VOCDataloader, COCODataloader
from .data_loader import PaddedCollateDataloader
import torch
from torch.utils.data import Dataset
import os


def _default_transforms(img_size=(640, 640)):
    """构建一组默认的 transforms（应用于 Mosaic/MixUp 之后的输出）。
    注意：这是轻量默认，用户可通过参数传入自定义 transforms。
    """
    transforms = [
        # Resize/letterbox 通常在 Mosaic 后仍然需要以保证输入尺寸一致
        ResizeTransform(img_size, letterbox=True),
        RandomFlipTransform(p=0.5),
        BoxFormatTransform(in_fmt='xyxy', out_fmt='cxcywh'),
        ToTensorTransform(),
        NormalizeTransform(
            mean=torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1),
            std=torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1),
        ),
    ]
    return ComposeTransforms(transforms)


class TransformedDataset(Dataset):
    """
    轻量包装器：在外部统一对 dataset 返回的 (image, target) 应用 transforms。
    这样我们无需修改原有的 MosaicDataset/MixUpDataset/VOCDataset 的实现，降低耦合。
    """
    def __init__(self, dataset, transforms=None):
        self.dataset = dataset
        self.transforms = transforms

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        image, target = self.dataset[idx]
        if self.transforms is not None:
            image, target = self.transforms(image, target)
        return image, target


def create_dataloader(
    dataset_type,
    img_dir=None,  # 设为可选
    ann_path=None,  # 设为可选
    batch_size=4,
    img_size=(640, 640),
    shuffle=True,
    num_workers=4,
    transforms=None,
    use_mosaic=False,
    mosaic_size=(640, 640),
    use_mixup=False,
    mixup_alpha=1.5,
    use_color_augment=False,  # 新增参数
    use_padded_collate=True,
    pin_memory=True,
    prefetch_factor=2,
    persistent_workers=True,
    drop_last=False,
    **kwargs,
):
    """
    扩展后的数据加载器工厂，支持 Mosaic 与 MixUp 的按需包装。

    包装顺序（非常重要）：
        原始 dataset -> (MosaicDataset) -> (MixUpDataset) -> TransformedDataset (统一 apply transforms)

    :param use_mosaic: 是否使用 Mosaic 包装
    :param mosaic_size: Mosaic 输出尺寸 (H, W)
    :param use_mixup: 是否使用 MixUp 包装
    :param mixup_alpha: MixUp 的 alpha 参数
    :param transforms: 若提供，将在所有包装之后（即 Mosaic/MixUp 后）统一应用；若为 None，会使用一组合理的默认 transforms
    :param kwargs: 传递给底层 dataset 的其他参数
    """

    # 1) 创建基础 dataset（不在此处应用 transforms）
    if dataset_type.lower() == 'voc':
        # VOCDataset 构造签名: (img_dir, ann_path, ann_dir, class_names, transforms=None)
        # 我们把 transforms 设为 None 以便后面统一应用
        dataset = VOCDataset(img_dir, ann_path, transforms=None, **kwargs)
        dataloader_cls = VOCDataloader
    elif dataset_type.lower() == 'coco':
        # 对于 COCO，支持两种调用方式：
        # 1. 传统方式：img_dir, ann_path
        # 2. 新方式：data_dir, name
        if 'data_dir' in kwargs and 'name' in kwargs:
            # 新方式：从 data_dir 和 name 构建路径
            data_dir = kwargs.pop('data_dir')
            name = kwargs.pop('name')
            img_dir = os.path.join(data_dir, name)
            ann_path = os.path.join(data_dir, "annotations", f"instances_{name}.json")
        # 无论哪种方式，现在 img_dir 和 ann_path 都应该被设置
        dataset = COCODataset(img_dir=img_dir, ann_path=ann_path, transforms=None, **kwargs)
        dataloader_cls = COCODataloader
    else:
        raise ValueError(f"Unsupported dataset type: {dataset_type}")

    # 2) 按需包装 Mosaic -> MixUp
    if use_mosaic:
        dataset = MosaicDataset(dataset, img_size=mosaic_size, mosaic_prob=1.0)

    # MixUp 期望输入为 tensor（含 C,H,W 维度），因此当启用 MixUp 时
    # 我们必须先将 dataset 的输出通过 transforms 转为 tensor，再传入 MixUpDataset。
    if use_mixup:
        # 如果用户未传入 transforms，构建默认的一套（包含 ToTensor）
        if transforms is None:
            transforms = _default_transforms(img_size=mosaic_size)
        # 先在外部把 transforms 应用于当前 dataset（Mosaic 已经可能存在）
        dataset = TransformedDataset(dataset, transforms=transforms)
        # 然后包装 MixUp（MixUp 会接收 tensor-input dataset）
        dataset = MixUpDataset(dataset, alpha=mixup_alpha)
    else:
        # 不使用 MixUp 的情况：在所有包装之后统一应用 transforms
        if transforms is None:
            transforms = _default_transforms(img_size=mosaic_size)
        dataset = TransformedDataset(dataset, transforms=transforms)

    # 4) 创建 dataloader
    if use_padded_collate:
        # 使用 PaddedCollate 实现
        dataloader = PaddedCollateDataloader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            prefetch_factor=prefetch_factor,
            persistent_workers=persistent_workers,
            drop_last=drop_last,
        )
    else:
        dataloader = dataloader_cls(dataset, batch_size, shuffle, num_workers)

    return dataloader

