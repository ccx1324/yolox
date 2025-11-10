import torch
from torch.utils.data import DataLoader
from typing import List, Tuple, Dict, Any


class PaddedCollateDataloaderPrototype:
    """Prototype of PaddedCollateDataloader used for testing before integration.

    Usage:
        dataset: yields (image: Tensor[C,H,W], target: dict with keys 'boxes' [N,4], 'labels' [N])
        loader = PaddedCollateDataloaderPrototype(dataset, batch_size=4, num_workers=0)
        for images, targets in loader:
            ...

    This class is intentionally standalone to avoid changing existing code paths.
    """

    def __init__(
        self,
        dataset,
        batch_size: int = 8,
        shuffle: bool = True,
        num_workers: int = 0,
        pin_memory: bool = True,
        prefetch_factor: int = 2,
        persistent_workers: bool = False,
        drop_last: bool = False,
    ):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.prefetch_factor = prefetch_factor
        self.persistent_workers = persistent_workers and num_workers > 0
        self.drop_last = drop_last

        self.data_loader = self._create_data_loader()

    def _collate_fn(self, batch: List[Tuple[torch.Tensor, Dict[str, Any]]]):
        # batch: list of (image[C,H,W], target dict)
        images, targets = zip(*batch)

        # image padding to max H,W in batch
        max_h = max(img.shape[1] for img in images)
        max_w = max(img.shape[2] for img in images)
        bsz = len(images)
        c = images[0].shape[0]

        # create padded images (on CPU tensors; DataLoader pin_memory will handle transfer)
        device = images[0].device
        dtype = images[0].dtype
        padded_images = torch.zeros((bsz, c, max_h, max_w), dtype=dtype, device=device)
        for i, img in enumerate(images):
            _, h, w = img.shape
            padded_images[i, :, :h, :w] = img

        # targets padding: determine max number of boxes
        max_num_gt = 0
        for t in targets:
            boxes = t.get('boxes')
            if boxes is None:
                continue
            # boxes could be Tensor or list
            num = int(boxes.shape[0]) if hasattr(boxes, 'shape') else len(boxes)
            if num > max_num_gt:
                max_num_gt = num

        if max_num_gt == 0:
            # no gt in batch: return shape (B,1,5) filled with -1
            padded_targets = torch.full((bsz, 1, 5), -1.0, dtype=torch.float32, device=device)
        else:
            padded_targets = torch.full((bsz, max_num_gt, 5), -1.0, dtype=torch.float32, device=device)
            for i, t in enumerate(targets):
                boxes = t.get('boxes')
                labels = t.get('labels')
                if boxes is None or len(boxes) == 0:
                    continue
                # ensure tensors
                boxes_t = boxes if isinstance(boxes, torch.Tensor) else torch.tensor(boxes, dtype=torch.float32)
                labels_t = labels if isinstance(labels, torch.Tensor) else torch.tensor(labels, dtype=torch.float32)

                n = boxes_t.shape[0]
                # expected boxes format: (N,4) representing cx,cy,w,h or x1,y1,x2,y2 depending on project
                padded_targets[i, :n, 0] = labels_t.float()
                # copy boxes into positions 1:5
                padded_targets[i, :n, 1:5] = boxes_t.float()

        return padded_images, padded_targets

    def _create_data_loader(self):
        kwargs = dict(
            batch_size=self.batch_size,
            shuffle=self.shuffle,
            num_workers=self.num_workers,
            collate_fn=self._collate_fn,
            pin_memory=self.pin_memory,
            drop_last=self.drop_last,
        )
        # prefetch_factor and persistent_workers are only supported when num_workers>0
        if self.num_workers > 0:
            kwargs['prefetch_factor'] = self.prefetch_factor
            kwargs['persistent_workers'] = self.persistent_workers

        return DataLoader(self.dataset, **kwargs)

    def __iter__(self):
        return iter(self.data_loader)

    def __len__(self):
        return len(self.data_loader)
