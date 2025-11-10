import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
import os

class Visualizer:
    """
    一个用于可视化的类，可以处理来自dataloader、单个图像+标签以及模型预测的可视化。
    """
    def __init__(self, class_names, font_path=None, font_size=15, denorm_mean=None, denorm_std=None):
        """
        初始化Visualizer。

        Args:
            class_names (list): 类别名称列表。
            font_path (str, optional): .ttf 字体文件的路径。如果为None或找不到，则使用默认字体。
            font_size (int, optional): 标签的字体大小。
        """
        if not isinstance(class_names, (list, tuple)):
            raise TypeError(f"class_names 必须是列表或元组, 但得到了 {type(class_names)}")
            
        self.class_names = class_names
        self.num_classes = len(class_names)
        self.colors = self._get_colors()
        # 反归一化参数（可选）
        self.denorm_mean = None
        self.denorm_std = None
        if denorm_mean is not None and denorm_std is not None:
            try:
                import torch as _torch
                m = _torch.tensor(denorm_mean, dtype=_torch.float32).view(-1, 1, 1)
                s = _torch.tensor(denorm_std, dtype=_torch.float32).view(-1, 1, 1)
                self.denorm_mean = m
                self.denorm_std = s
            except Exception:
                # 即使失败也不影响可视化的其他功能
                self.denorm_mean = None
                self.denorm_std = None
        
        # 尝试加载指定字体，失败或未提供则使用默认字体
        try:
            if font_path:
                self.font = ImageFont.truetype(font_path, font_size)
            else:
                # 如果未传入 font_path，直接使用默认字体，避免传 None 给 truetype
                self.font = ImageFont.load_default()
        except (IOError, TypeError, AttributeError, OSError):
            # 某些 Pillow 版本在传入不合法字体时会抛出 AttributeError
            self.font = ImageFont.load_default()

    def _get_colors(self):
        """为每个类别生成独特的颜色。"""
        # 使用HSV色彩空间生成区分度高的颜色
        hsv_tuples = [(x / self.num_classes, 1., 1.) for x in range(self.num_classes)]
        colors = [tuple(int(c * 255) for c in hsv) for hsv in hsv_tuples]
        # 将HSV颜色转换为Pillow可用的RGB颜色
        rgb_colors = [tuple(int(c) for c in cv2.cvtColor(np.array([[color]], dtype=np.uint8), cv2.COLOR_HSV2RGB)[0][0]) for color in colors]
        
        # 打乱颜色顺序以增加相邻类别的颜色差异
        np.random.seed(42)
        np.random.shuffle(rgb_colors)
        np.random.seed(None)
        return rgb_colors

    def _draw_box(self, draw, box, label, score, color):
        """在Pillow Draw对象上绘制单个边界框和标签。"""
        xmin, ymin, xmax, ymax = box
        
        # 绘制边界框
        draw.rectangle([xmin, ymin, xmax, ymax], outline=color, width=2)
        
        # 准备标签文本
        text = f"{label}"
        if score is not None:
            text += f": {score:.2f}"
            
        # 获取文本尺寸
        try:
            text_bbox = draw.textbbox((xmin, ymin), text, font=self.font)
        except TypeError: # 兼容旧版Pillow
            text_size = draw.textsize(text, font=self.font)
            text_bbox = (xmin, ymin, xmin + text_size[0], ymin + text_size[1])

        text_width = text_bbox[2] - text_bbox[0]
        text_height = text_bbox[3] - text_bbox[1]
        
        # 绘制文本背景
        bg_ymin = max(0, ymin - text_height - 2)
        bg_ymax = ymin
        draw.rectangle([xmin, bg_ymin, xmin + text_width + 4, bg_ymax], fill=color)
        
        # 绘制文本
        draw.text((xmin + 2, bg_ymin), text, fill=(255, 255, 255), font=self.font)

    def _tensor_to_pil(self, tensor_image):
        """将PyTorch张量图像转换为Pillow图像。"""
        # 复制到 CPU，进行可选反归一化
        t = tensor_image.detach().cpu().float()
        if self.denorm_mean is not None and self.denorm_std is not None and t.ndim == 3 and t.shape[0] in (1, 3):
            # 反归一化：x = x * std + mean
            t = t * self.denorm_std + self.denorm_mean
        # 限制到 [0,1]
        t = t.clamp(0.0, 1.0)
        # (C,H,W)->(H,W,C)
        image = t.permute(1, 2, 0).numpy()
        # [0,1]->[0,255]
        image = (image * 255.0 + 0.5).astype(np.uint8)
        # 确保是RGB格式
        if image.shape[2] == 1:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        return Image.fromarray(image)

    def show_image(self, image, save_path=None):
        """
        显示或保存单张图片。
        
        Args:
            image (torch.Tensor or np.ndarray or PIL.Image): 输入图像。
            save_path (str, optional): 保存路径。如果提供，则保存图像而不是显示。
        """
        if isinstance(image, torch.Tensor):
            pil_image = self._tensor_to_pil(image)
        elif isinstance(image, np.ndarray):
            pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        elif isinstance(image, Image.Image):
            pil_image = image
        else:
            raise TypeError(f"不支持的图像类型: {type(image)}")

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            pil_image.save(save_path)
            print(f"图像已保存到: {save_path}")
        else:
            pil_image.show()

    def show_image_with_targets(self, image, targets, save_path=None):
        """
        可视化带有真实标签（targets）的单个图像。

        Args:
            image (torch.Tensor): (3, H, W) 格式的图像张量。
            targets (torch.Tensor): (N, 5) 格式的标签张量，每行为 [class_id, xmin, ymin, xmax, ymax]。
            save_path (str, optional): 保存路径。
        """
        pil_image = self._tensor_to_pil(image)
        draw = ImageDraw.Draw(pil_image)
        
        for target in targets:
            class_id = int(target[0])
            # 兼容可选置信度：当 targets 的列数>=6 时，第6列视为score
            if len(target) >= 6:
                box = target[1:5]
                try:
                    score = float(target[5])
                except Exception:
                    score = None
            else:
                box = target[1:]
                score = None
            
            if class_id < self.num_classes:
                label = self.class_names[class_id]
                color = self.colors[class_id]
                self._draw_box(draw, box, label, score=score, color=color)
        
        self.show_image(pil_image, save_path)

    def show_image_with_targets_safe(self, image, targets, save_path=None):
        """
        安全版的 show_image_with_targets：在调用原有绘制逻辑之前对 boxes 做规范化处理，
        包括：排序坐标（确保 xmin<=xmax, ymin<=ymax）、裁剪到图像边界、以及跳过宽或高为0的无效框。

        该方法不会修改原有的 `show_image_with_targets` 行为（若输入合法则等价），只在遇到异常或不规范坐标时进行保护性修正。
        """
        # 如果没有 targets，直接调用原方法
        if targets is None or (isinstance(targets, torch.Tensor) and targets.numel() == 0):
            return self.show_image_with_targets(image, targets, save_path=save_path)

        # 获取图像尺寸（像素）
        if isinstance(image, torch.Tensor):
            H, W = image.shape[1], image.shape[2]
        elif isinstance(image, np.ndarray):
            H, W = image.shape[0], image.shape[1]
        else:
            # PIL Image
            H, W = image.size[1], image.size[0]

        cleaned = []
        for t in targets:
            try:
                cls_id = int(t[0].item()) if isinstance(t[0], torch.Tensor) else int(t[0])
                x1 = float(t[1].item()) if isinstance(t[1], torch.Tensor) else float(t[1])
                y1 = float(t[2].item()) if isinstance(t[2], torch.Tensor) else float(t[2])
                x2 = float(t[3].item()) if isinstance(t[3], torch.Tensor) else float(t[3])
                y2 = float(t[4].item()) if isinstance(t[4], torch.Tensor) else float(t[4])
            except Exception:
                # skip malformed target
                continue

            # ensure ordering
            xmin, xmax = (x1, x2) if x1 <= x2 else (x2, x1)
            ymin, ymax = (y1, y2) if y1 <= y2 else (y2, y1)

            # clamp to image bounds
            xmin = max(0.0, min(xmin, W))
            xmax = max(0.0, min(xmax, W))
            ymin = max(0.0, min(ymin, H))
            ymax = max(0.0, min(ymax, H))

            # skip degenerate boxes
            if (xmax - xmin) < 1.0 or (ymax - ymin) < 1.0:
                continue

            cleaned.append([cls_id, xmin, ymin, xmax, ymax])

        if len(cleaned) == 0:
            cleaned_t = torch.empty((0, 5))
        else:
            cleaned_t = torch.tensor(cleaned, dtype=torch.float32)

        return self.show_image_with_targets(image, cleaned_t, save_path=save_path)

    def show_from_dataloader(self, dataloader, count=1, save_dir=None):
        """
        从dataloader中取样并可视化。

        Args:
            dataloader: PyTorch DataLoader实例。
            count (int): 要可视化的图像数量。
            save_dir (str, optional): 保存图像的目录。如果提供，则保存而不是显示。
        """
        # 从dataloader中获取一个批次
        images, targets = next(iter(dataloader))
        
        num_to_show = min(count, images.size(0))
        
        for i in range(num_to_show):
            image = images[i]
            # targets的格式通常是 (batch_idx, class_id, x, y, w, h)
            # 我们需要筛选出当前图像的标签
            current_targets = targets[targets[:, 0] == i]
            
            # 假设dataloader输出的target格式为 [batch_idx, class_id, x_center, y_center, w, h]
            # 需要转换为 [class_id, xmin, ymin, xmax, ymax]
            # 注意：这里的转换逻辑需要根据你dataloader的实际输出格式进行调整！
            h, w = image.shape[1:]
            boxes_xywh = current_targets[:, 2:]
            boxes_xyxy = torch.zeros_like(boxes_xywh)
            boxes_xyxy[:, 0] = (boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2) * w
            boxes_xyxy[:, 1] = (boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2) * h
            boxes_xyxy[:, 2] = (boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2) * w
            boxes_xyxy[:, 3] = (boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2) * h
            
            formatted_targets = torch.cat([current_targets[:, 1:2], boxes_xyxy], dim=1)
            
            save_path = os.path.join(save_dir, f"dataloader_sample_{i}.jpg") if save_dir else None
            self.show_image_with_targets(image, formatted_targets, save_path)

    def show_image_with_predictions(self, image, predictions, score_threshold=0.3, save_path=None):
        """
        可视化带有模型预测结果的单个图像。

        Args:
            image (torch.Tensor or np.ndarray or PIL.Image): 输入图像。
            predictions (torch.Tensor or np.ndarray): (N, 6) 格式的预测结果，
                                                       每行为 [xmin, ymin, xmax, ymax, score, class_id]。
            score_threshold (float): 用于过滤预测结果的置信度阈值。
            save_path (str, optional): 保存路径。
        """
        if isinstance(image, torch.Tensor):
            pil_image = self._tensor_to_pil(image)
        elif isinstance(image, np.ndarray):
            pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        else:
            pil_image = image

        draw = ImageDraw.Draw(pil_image)
        
        if isinstance(predictions, np.ndarray):
            predictions = torch.from_numpy(predictions)
            
        for pred in predictions:
            score = pred[4]
            if score < score_threshold:
                continue
            
            box = pred[:4]
            class_id = int(pred[5])
            
            if class_id < self.num_classes:
                label = self.class_names[class_id]
                color = self.colors[class_id]
                self._draw_box(draw, box, label, score.item(), color=color)
        
        self.show_image(pil_image, save_path)

    def show_targets_and_predictions(self, image, targets, predictions, score_threshold=0.3, save_path=None):
        """
        在同一张图上同时可视化 GT 与预测框。

        Args:
            image (torch.Tensor or np.ndarray or PIL.Image): 输入图像。
            targets (torch.Tensor): (N, 5) 或 (N, 6) GT，前 5 列为 [cls, x1, y1, x2, y2]，可选第 6 列 score。
            predictions (torch.Tensor or np.ndarray): (M, 6) 预测 [x1, y1, x2, y2, score, cls]。
            score_threshold (float): 预测过滤阈值。
            save_path (str, optional): 保存路径。
        """
        # 转成 PIL
        if isinstance(image, torch.Tensor):
            pil_image = self._tensor_to_pil(image)
        elif isinstance(image, np.ndarray):
            pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        else:
            pil_image = image

        draw = ImageDraw.Draw(pil_image)

        # 获取图像尺寸用于裁剪
        if isinstance(image, torch.Tensor):
            H, W = image.shape[1], image.shape[2]
        elif isinstance(image, np.ndarray):
            H, W = image.shape[0], image.shape[1]
        else:
            W, H = image.size

        def _clean_box(box):
            # box: tensor or array-like [x1,y1,x2,y2]
            bx = [float(v) for v in box]
            x1, y1, x2, y2 = bx
            # ensure ordering
            xmin, xmax = (x1, x2) if x1 <= x2 else (x2, x1)
            ymin, ymax = (y1, y2) if y1 <= y2 else (y2, y1)
            # clamp
            xmin = max(0.0, min(xmin, W))
            xmax = max(0.0, min(xmax, W))
            ymin = max(0.0, min(ymin, H))
            ymax = max(0.0, min(ymax, H))
            # skip degenerate
            if (xmax - xmin) < 1.0 or (ymax - ymin) < 1.0:
                return None
            return [xmin, ymin, xmax, ymax]

        # 画 GT（前缀 GT: ）
        cleaned_targets = []
        if isinstance(targets, np.ndarray):
            targets = torch.from_numpy(targets)
        if isinstance(targets, torch.Tensor) and targets.numel() > 0:
            for t in targets:
                try:
                    cls_id = int(t[0])
                except Exception:
                    continue
                if cls_id < 0 or cls_id >= self.num_classes:
                    continue
                if t.shape[0] >= 6:
                    raw_box = t[1:5]
                else:
                    raw_box = t[1:]
                clean = _clean_box(raw_box)
                if clean is None:
                    continue
                cleaned_targets.append((cls_id, clean))

        for cls_id, box in cleaned_targets:
            label = f"GT {self.class_names[cls_id]}"
            color = self.colors[cls_id]
            # draw using integers
            self._draw_box(draw, [int(round(v)) for v in box], label, score=None, color=color)

        # 画预测
        cleaned_preds = []
        if isinstance(predictions, np.ndarray):
            predictions = torch.from_numpy(predictions)
        if isinstance(predictions, torch.Tensor) and predictions.numel() > 0:
            for p in predictions:
                try:
                    score = float(p[4])
                except Exception:
                    continue
                if score < score_threshold:
                    continue
                cls_id = int(p[5]) if p.shape[0] > 5 else -1
                if cls_id < 0 or cls_id >= self.num_classes:
                    continue
                raw_box = p[:4]
                clean = _clean_box(raw_box)
                if clean is None:
                    continue
                cleaned_preds.append((cls_id, clean, score))

        for cls_id, box, score in cleaned_preds:
            label = self.class_names[cls_id]
            color = self.colors[cls_id]
            self._draw_box(draw, [int(round(v)) for v in box], label, score=score, color=color)

        self.show_image(pil_image, save_path)

    def show_side_by_side_predictions_targets(self, image, targets, predictions, score_threshold=0.3, save_path=None):
        """
        合并两张图对比：左图只显示预测，右图只显示标注（GT）。

        Args:
            image (torch.Tensor or np.ndarray or PIL.Image): 输入图像。
            targets (torch.Tensor or np.ndarray): (N, 5) 或 (N, 6) GT，前 5 列为 [cls, x1, y1, x2, y2]，可选第 6 列 score。
            predictions (torch.Tensor or np.ndarray): (M, 6) 预测 [x1, y1, x2, y2, score, cls]。
            score_threshold (float): 预测过滤阈值。
            save_path (str, optional): 保存路径。
        """
        # 准备左右两张底图
        if isinstance(image, torch.Tensor):
            pil_left = self._tensor_to_pil(image)
            pil_right = self._tensor_to_pil(image)
        elif isinstance(image, np.ndarray):
            pil_left = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            pil_right = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        else:
            pil_left = image.copy()
            pil_right = image.copy()

        # 用于裁剪坐标
        if isinstance(image, torch.Tensor):
            H, W = image.shape[1], image.shape[2]
        elif isinstance(image, np.ndarray):
            H, W = image.shape[0], image.shape[1]
        else:
            W, H = image.size

        def _clean_box_xyxy(box):
            bx = [float(v) for v in box]
            x1, y1, x2, y2 = bx
            xmin, xmax = (x1, x2) if x1 <= x2 else (x2, x1)
            ymin, ymax = (y1, y2) if y1 <= y2 else (y2, y1)
            xmin = max(0.0, min(xmin, W))
            xmax = max(0.0, min(xmax, W))
            ymin = max(0.0, min(ymin, H))
            ymax = max(0.0, min(ymax, H))
            if (xmax - xmin) < 1.0 or (ymax - ymin) < 1.0:
                return None
            return [xmin, ymin, xmax, ymax]

        # 左图：画预测
        draw_left = ImageDraw.Draw(pil_left)
        preds_tensor = torch.from_numpy(predictions) if isinstance(predictions, np.ndarray) else predictions
        if isinstance(preds_tensor, torch.Tensor) and preds_tensor.numel() > 0:
            for p in preds_tensor:
                try:
                    score = float(p[4])
                except Exception:
                    continue
                if score < score_threshold:
                    continue
                cls_id = int(p[5]) if p.shape[0] > 5 else -1
                if cls_id < 0 or cls_id >= self.num_classes:
                    continue
                clean = _clean_box_xyxy(p[:4])
                if clean is None:
                    continue
                label = self.class_names[cls_id]
                color = self.colors[cls_id]
                self._draw_box(draw_left, [int(round(v)) for v in clean], label, score=score, color=color)

        # 右图：画 GT
        draw_right = ImageDraw.Draw(pil_right)
        tgts_tensor = torch.from_numpy(targets) if isinstance(targets, np.ndarray) else targets
        if isinstance(tgts_tensor, torch.Tensor) and tgts_tensor.numel() > 0:
            for t in tgts_tensor:
                try:
                    cls_id = int(t[0])
                except Exception:
                    continue
                if cls_id < 0 or cls_id >= self.num_classes:
                    continue
                raw_box = t[1:5] if t.shape[0] >= 6 else t[1:]
                clean = _clean_box_xyxy(raw_box)
                if clean is None:
                    continue
                label = f"GT {self.class_names[cls_id]}"
                color = self.colors[cls_id]
                self._draw_box(draw_right, [int(round(v)) for v in clean], label, score=None, color=color)

        # 合并左右图
        total_w = pil_left.width + pil_right.width
        total_h = max(pil_left.height, pil_right.height)
        canvas = Image.new('RGB', (total_w, total_h), (0, 0, 0))
        canvas.paste(pil_left, (0, 0))
        canvas.paste(pil_right, (pil_left.width, 0))

        self.show_image(canvas, save_path)

    def show_inference_result(self, original_img, detections, input_size, score_threshold=0.3, save_path=None):
        """
        可视化推理结果，包含从模型输入尺寸到原始图像尺寸的坐标变换。

        Args:
            original_img (np.ndarray): 原始图像 (H, W, C)，BGR格式。
            detections (torch.Tensor or np.ndarray): (N, 6) 格式的预测结果，
                                                       来自模型输出，坐标基于 input_size。
                                                       每行为 [xmin, ymin, xmax, ymax, score, class_id]。
            input_size (tuple): 模型的输入尺寸 (height, width)。
            score_threshold (float): 用于过滤预测结果的置信度阈值。
            save_path (str, optional): 保存路径。
        """
        if detections is None or detections.shape[0] == 0:
            self.show_image(original_img, save_path)
            return

        # 1. 将检测框坐标从输入尺寸映射回原始图像尺寸
        scale = min(input_size[0] / original_img.shape[0], input_size[1] / original_img.shape[1])
        
        # 2. 计算padding
        pad_x = (input_size[1] - original_img.shape[1] * scale) / 2
        pad_y = (input_size[0] - original_img.shape[0] * scale) / 2
        
        # 3. 调整坐标
        dets = detections.clone() if isinstance(detections, torch.Tensor) else detections.copy()
        dets[:, 0] = (dets[:, 0] - pad_x) / scale
        dets[:, 1] = (dets[:, 1] - pad_y) / scale
        dets[:, 2] = (dets[:, 2] - pad_x) / scale
        dets[:, 3] = (dets[:, 3] - pad_y) / scale

        # 确保坐标在图像范围内
        dets[:, [0, 2]] = dets[:, [0, 2]].clip(0, original_img.shape[1])
        dets[:, [1, 3]] = dets[:, [1, 3]].clip(0, original_img.shape[0])

        # 4. 绘制结果
        self.show_image_with_predictions(original_img, dets, score_threshold, save_path)
