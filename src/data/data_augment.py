from abc import ABC, abstractmethod
from ..utils import boxes
from PIL import Image
import torchvision.transforms.functional as F
import random
import torch
import numpy as np
import cv2

class BaseTransform(ABC):
    @abstractmethod
    def __call__(self, image, targets):
        pass

class ResizeTransform(BaseTransform):
    def __init__(self, target_size, letterbox=True):
        """
        :param target_size: (tuple) 目标尺寸 (H, W).
        :param letterbox: (bool) 是否使用 letterbox 缩放.
        """
        self.target_size = tuple(target_size)
        self.letterbox = letterbox

    def __call__(self, image, targets):
        """
        :param image: (PIL.Image) 输入图像.
        :param targets: (dict) 包含 'boxes' 的字典.
        :return: (PIL.Image, dict) 变换后的图像和标注.
        """
        targets = targets.copy()
        
        orig_w, orig_h = image.size

        if not self.letterbox:
            # 简单的拉伸缩放
            image = image.resize((self.target_size[1], self.target_size[0]), Image.Resampling.BICUBIC)
            if 'boxes' in targets and targets['boxes'].numel() > 0:
                scale_x = self.target_size[1] / orig_w
                scale_y = self.target_size[0] / orig_h
                boxes = targets['boxes'].clone()
                boxes[:, [0, 2]] *= scale_x
                boxes[:, [1, 3]] *= scale_y
                targets['boxes'] = boxes
            return image, targets

        # Letterbox 缩放
        scale = min(self.target_size[0] / orig_h, self.target_size[1] / orig_w)
        new_h, new_w = int(orig_h * scale), int(orig_w * scale)

        # 缩放图像
        image = image.resize((new_w, new_h), Image.Resampling.BICUBIC)

        # 创建一个灰色画布并粘贴
        new_image = Image.new('RGB', (self.target_size[1], self.target_size[0]), (128, 128, 128))
        pad_x = (self.target_size[1] - new_w) // 2
        pad_y = (self.target_size[0] - new_h) // 2
        new_image.paste(image, (pad_x, pad_y))

        if 'boxes' in targets and targets['boxes'].numel() > 0:
            boxes = targets['boxes'].clone()
            boxes[:, [0, 2]] = boxes[:, [0, 2]] * scale + pad_x
            boxes[:, [1, 3]] = boxes[:, [1, 3]] * scale + pad_y
            targets['boxes'] = boxes
            
        return new_image, targets

class RandomFlipTransform(BaseTransform):
    def __init__(self, p=0.5):
        """
        :param p: (float) 执行翻转的概率.
        """
        self.p = p

    def __call__(self, image, targets):
        """
        :param image: (PIL.Image) 输入图像.
        :param targets: (dict) 包含 'boxes' 的字典.
        :return: (PIL.Image, dict) 变换后的图像和标注.
        """
        targets = targets.copy()
        if random.random() < self.p:
            w, _ = image.size
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
            if 'boxes' in targets and targets['boxes'].numel() > 0:
                boxes = targets['boxes'].clone()
                x1 = boxes[:, 0].clone()
                x2 = boxes[:, 2].clone()
                boxes[:, 0] = w - x2
                boxes[:, 2] = w - x1
                targets['boxes'] = boxes
        return image, targets

class RandomHSVTransform(BaseTransform):
    """在 HSV 空间对图像进行随机颜色扰动。"""
    def __init__(self, h_gain=0.015, s_gain=0.7, v_gain=0.4):
        self.h_gain = h_gain
        self.s_gain = s_gain
        self.v_gain = v_gain

    def __call__(self, image, targets):
        if random.random() < 0.5: # 以 50% 概率应用
            img_np = np.array(image)
            r = np.random.uniform(-1, 1, 3) * [self.h_gain, self.s_gain, self.v_gain] + 1
            hue, sat, val = cv2.split(cv2.cvtColor(img_np, cv2.COLOR_RGB2HSV))
            dtype = img_np.dtype

            x = np.arange(0, 256, dtype=r.dtype)
            lut_hue = ((x * r[0]) % 180).astype(dtype)
            lut_sat = np.clip(x * r[1], 0, 255).astype(dtype)
            lut_val = np.clip(x * r[2], 0, 255).astype(dtype)

            im_hsv = cv2.merge((cv2.LUT(hue, lut_hue), cv2.LUT(sat, lut_sat), cv2.LUT(val, lut_val)))
            image = cv2.cvtColor(im_hsv, cv2.COLOR_HSV2BGR)
            return image, targets
        return image, targets


class BoxFormatTransform(BaseTransform):
    """
    Converts bounding box format.
    """
    def __init__(self, in_fmt='xyxy', out_fmt='cxcywh'):
        self.in_fmt = in_fmt
        self.out_fmt = out_fmt

    def __call__(self, image, labels):
        if self.in_fmt == 'xyxy' and self.out_fmt == 'cxcywh':
            boxes = labels[:, 1:]
            cx = (boxes[:, 0] + boxes[:, 2]) / 2
            cy = (boxes[:, 1] + boxes[:, 3]) / 2
            w = boxes[:, 2] - boxes[:, 0]
            h = boxes[:, 3] - boxes[:, 1]
            labels[:, 1:] = torch.stack([cx, cy, w, h], dim=1)
        # 可以根据需要添加其他格式的转换
        return image, labels


class BGR2RGBTransform(BaseTransform):
    """
    Converts image from BGR to RGB color space.
    OpenCV loads images in BGR, while many other libraries (like matplotlib)
    expect RGB.
    """
    def __call__(self, image, labels=None):
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if labels is not None:
            return image, labels
        return image


class ToTensorTransform(BaseTransform):
    """
    Converts numpy.ndarray (H, W, C) to torch.Tensor (C, H, W).
    """
    def __call__(self, image, targets):
        """
        :param image: (PIL.Image or np.ndarray) 输入图像.
        :param targets: (dict) 标注字典.
        :return: (torch.Tensor, dict) 变换后的张量和标注.
        """
        tensor_image = F.to_tensor(image)
        return tensor_image, targets


# 归一化
class NormalizeTransform(BaseTransform):
    """使用指定的均值和标准差对 Tensor 进行归一化。"""
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, image_tensor, targets):
        if not isinstance(image_tensor, torch.Tensor):
            raise TypeError(f"Input to NormalizeTransform should be a Tensor, but got {type(image_tensor)}")
        
        normalized_image = F.normalize(image_tensor, mean=self.mean, std=self.std)
        return normalized_image, targets


# 新增：边界框格式转换策略
class BoxFormatTransform(BaseTransform):
    def __init__(self, in_fmt='xyxy', out_fmt='cxcywh'):
        self.in_fmt = in_fmt
        self.out_fmt = out_fmt

    def __call__(self, image, targets):
        if 'boxes' in targets and targets['boxes'].numel() > 0:
            if self.in_fmt == 'xyxy' and self.out_fmt == 'cxcywh':
                targets['boxes'] = boxes.xyxy_to_cxcywh(targets['boxes'])
            # 可以添加更多转换逻辑
        return image, targets

# 组合多个变换
class ComposeTransforms(BaseTransform):
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, image, targets):
        for t in self.transforms:
            image, targets = t(image, targets)
        return image, targets