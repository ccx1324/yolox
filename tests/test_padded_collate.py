import torch
import random
from src.data.padded_collate import PaddedCollateDataloaderPrototype


class MockDataset:
    def __init__(self, n=100, min_h=200, max_h=400, min_w=200, max_w=400, max_boxes=5):
        self.n = n
        self.min_h = min_h
        self.max_h = max_h
        self.min_w = min_w
        self.max_w = max_w
        self.max_boxes = max_boxes

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        # random image size
        h = random.randint(self.min_h, self.max_h)
        w = random.randint(self.min_w, self.max_w)
        # image tensor C,H,W in [0,1]
        img = torch.rand(3, h, w, dtype=torch.float32)

        # random number of boxes
        num = random.randint(0, self.max_boxes)
        if num == 0:
            boxes = torch.empty((0, 4), dtype=torch.float32)
            labels = torch.empty((0,), dtype=torch.int64)
        else:
            # boxes as cx,cy,w,h normalized to [0,1]
            boxes = torch.rand(num, 4, dtype=torch.float32)
            labels = torch.randint(0, 10, (num,), dtype=torch.int64)

        target = {"boxes": boxes, "labels": labels}
        return img, target


def test_padded_collate_output_format():
    dataset = MockDataset(n=20, min_h=64, max_h=128, min_w=64, max_w=128, max_boxes=4)
    loader = PaddedCollateDataloaderPrototype(dataset, batch_size=4, num_workers=0)

    images, targets = next(iter(loader))

    # types
    assert isinstance(images, torch.Tensor)
    assert isinstance(targets, torch.Tensor)

    # shapes
    assert images.ndim == 4  # (B,C,H,W)
    assert targets.ndim == 3  # (B, max_gt, 5)

    bsz = images.shape[0]
    assert bsz == 4
    assert images.shape[1] == 3
    assert targets.shape[0] == 4
    assert targets.shape[2] == 5

    # pad values: entries with class == -1 should have all -1 in row
    for i in range(bsz):
        row0 = targets[i]
        # find rows where class == -1
        mask = (row0[:, 0] == -1)
        if mask.any():
            # all columns in these rows must be -1
            assert torch.all(row0[mask] == -1.0)

    # values dtype
    assert images.dtype == torch.float32
    assert targets.dtype == torch.float32


def test_padded_collate_no_boxes_batch():
    # dataset where every sample has zero boxes
    class EmptyBoxDataset(MockDataset):
        def __getitem__(self, idx):
            h = random.randint(self.min_h, self.max_h)
            w = random.randint(self.min_w, self.max_w)
            img = torch.rand(3, h, w, dtype=torch.float32)
            target = {"boxes": torch.empty((0, 4), dtype=torch.float32), "labels": torch.empty((0,), dtype=torch.int64)}
            return img, target

    dataset = EmptyBoxDataset(n=8, min_h=64, max_h=80, min_w=64, max_w=80, max_boxes=0)
    loader = PaddedCollateDataloaderPrototype(dataset, batch_size=4, num_workers=0)
    images, targets = next(iter(loader))

    # targets shape should be (B,1,5) and filled with -1
    assert targets.shape[0] == 4
    assert targets.shape[1] == 1
    assert torch.all(targets == -1.0)
