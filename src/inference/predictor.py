import torch
import torch.nn as nn
import cv2
import numpy as np
from typing import Optional, List, Union, Callable

from ..models import create_yolox_model
from .postprocess import PostProcessor
from .utils import preprocess_image
from ..utils.show import Visualizer
from ..trainer.checkpoint import CheckpointHandler
from .adapters import BaseAdapter, TinyDetectorAdapter
import os

class Predictor:
    def __init__(
        self,
        conf_thresh: float = 0.25,
        nms_thresh: float = 0.45,
        device: str = 'cuda',
        # 选项一：直接传入已实例化的模型
        model: Optional[nn.Module] = None,
        # 选项二：通过参数创建模型
        model_path: Optional[str] = None,
        model_name: str = 'yolox-s',
        class_names: Optional[List[str]] = None,
        # 新增选项：传入一个 adapter
        adapter: Optional[Union[str, Callable]] = None
    ):
        self.device = device
        self.conf_thresh = conf_thresh
        self.nms_thresh = nms_thresh
        
        # 用于缓存 priors 和 strides
        self.priors_cache = {}
        self.strides = [8, 16, 32]  # YOLOX 默认步幅

        # 处理 Adapter
        self.adapter: Optional[BaseAdapter] = None
        self.adapter_context = None
        if adapter:
            if isinstance(adapter, str):
                if adapter.lower() == 'tiny':
                    self.adapter = TinyDetectorAdapter()
                else:
                    raise ValueError(f"Unknown adapter string: '{adapter}'.")
            elif callable(adapter):
                self.adapter = adapter
            else:
                raise TypeError(f"Adapter must be a string or a callable, but got {type(adapter)}")

        if model:
            # 场景一：直接使用传入的模型 (用于训练过程中的评估)
            self.model = model
            # 尝试从模型中获取 num_classes
            try:
                self.num_classes = self.model.head.num_classes
                # 假设 class_names 稍后会由 visualizer 设置，或在此场景下不需要
                self.class_names = [f'class_{i}' for i in range(self.num_classes)]
            except AttributeError:
                # 如果有 adapter，我们可以推迟这个错误，因为 adapter 可能会处理
                if not self.adapter:
                    raise ValueError("Provided model does not have a 'head.num_classes' attribute.")
                else:
                    # 否则，给一个默认值，adapter 的 prepare 阶段会覆盖它
                    self.num_classes = 1
                    self.class_names = ['class_0']
        elif model_path and class_names:
            # 场景二：创建新模型并加载权重 (用于独立推理)
            self.class_names = class_names
            self.num_classes = len(class_names)
            
            # 使用工厂函数初始化模型
            self.model = create_yolox_model(model_name=model_name, num_classes=self.num_classes, pretrained=False)
            
            # 使用 CheckpointHandler 加载权重
            handler = CheckpointHandler()
            checkpoint = handler.load(model_path)
            model_state_dict = handler.extract_model_state_dict(checkpoint)
            if model_state_dict:
                self.model.load_state_dict(model_state_dict, strict=False)
            else:
                # 如果无法提取，尝试直接加载整个检查点
                self.model.load_state_dict(checkpoint, strict=False)

            print(f"Model weights loaded from {model_path}")
        else:
            raise ValueError("Predictor must be initialized with either a 'model' object or with 'model_path' and 'class_names'.")

        self.model.to(self.device)
        self.model.eval()

        # 如果有 adapter，调用 prepare
        if self.adapter:
            self.adapter_context = self.adapter.prepare(self.model)
            # 使用 adapter 提供的 num_classes 更新 predictor 的状态
            if hasattr(self.adapter_context, 'num_classes'):
                self.num_classes = self.adapter_context.num_classes
                self.class_names = [f'class_{i}' for i in range(self.num_classes)]
        
        # 初始化后处理器
        self.post_processor = PostProcessor(self.conf_thresh, self.nms_thresh)

        # 初始化可视化工具
        self.visualizer = Visualizer(self.class_names)

    def _get_priors(self, device, dtype, featmap_sizes):
        """
        生成或从缓存中获取先验网格和步幅。
        与 YOLOXLoss._get_priors 保持一致。
        """
        cache_key = (tuple(tuple(s) for s in featmap_sizes), tuple(self.strides), device, dtype)
        if cache_key in self.priors_cache:
            return self.priors_cache[cache_key]

        priors_list = []
        strides_list = []
        
        for stride, (h, w) in zip(self.strides, featmap_sizes):
            grid_y, grid_x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij')
            
            # 将网格坐标和步幅展平
            priors = torch.stack((grid_x.flatten(), grid_y.flatten()), 1)
            strides = torch.full((len(priors), 1), stride)
            
            priors_list.append(priors)
            strides_list.append(strides)

        final_priors = torch.cat(priors_list).to(device=device, dtype=dtype)
        final_strides = torch.cat(strides_list).to(device=device, dtype=dtype)
        
        self.priors_cache[cache_key] = (final_priors, final_strides)
        return final_priors, final_strides

    @torch.no_grad()
    def __call__(self, images: torch.Tensor):
        """
        对预处理后的图像张量进行预测。
        这是为了在 Evaluator 回调中更方便地使用。
        """
        images = images.to(self.device)
        
        # 模型只返回原始特征图列表
        model_outputs = self.model(images)

        if self.adapter:
            # 如果有 adapter，使用它来转换模型输出
            raw_preds, priors, strides = self.adapter(model_outputs, self.adapter_context)
            if raw_preds is None: # Adapter 可能返回 None 表示无有效输出
                return [None] * images.shape[0]
        else:
            # 原有逻辑：处理 YOLOX 模型的标准输出
            raw_preds = model_outputs
            # 根据特征图尺寸生成 priors 和 strides
            featmap_sizes = [(p.shape[2], p.shape[3]) for p in raw_preds]
            priors, strides = self._get_priors(images.device, images.dtype, featmap_sizes)
        
        # 后处理
        detections = self.post_processor(raw_preds, priors, strides)
        return detections

    @torch.no_grad()
    def predict_from_path(self, image_path: str, input_size=(640, 640), score_threshold=0.3, visualize=True):
        # 1. 加载并预处理图像
        original_img, preprocessed_img = preprocess_image(image_path, input_size)
        
        # 2. 模型前向传播 (调用 __call__)
        detections = self(preprocessed_img.unsqueeze(0)) # 添加 batch 维度

        # 3. 结果可视化 (可选)
        if visualize:
            self.visualizer.show_inference_result(
                original_img=original_img,
                detections=detections[0], # 取出批次中的第一个结果
                input_size=input_size,
                score_threshold=score_threshold,
                save_path=None
            )
        
        return detections, original_img
