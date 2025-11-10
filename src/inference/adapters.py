from typing import Protocol, Tuple, List, Any, Optional
import torch
import math

class AdapterContext:
    """A simple data class to hold context prepared by an adapter."""
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)

class BaseAdapter(Protocol):
    """
    Protocol for an adapter that converts model outputs to a format
    consumable by the YOLOX PostProcessor.
    """
    def prepare(self, model: torch.nn.Module) -> AdapterContext:
        """
        Inspects the model and prepares a context object with static information
        needed for the conversion (e.g., number of classes).

        Args:
            model: The model instance.

        Returns:
            An AdapterContext object.
        """
        ...

    def __call__(self, outputs: Any, context: AdapterContext) -> Tuple[Optional[List[torch.Tensor]], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Converts the raw model outputs.

        Args:
            outputs: The raw output from the model's forward pass.
            context: The context object created by the `prepare` method.

        Returns:
            A tuple containing:
            - preds_list: List of Tensors, each [B, C, H, W], for PostProcessor.
            - priors: Tensor of shape [N, 2].
            - strides: Tensor of shape [N, 1].
        """
        ...


class TinyDetectorAdapter:
    """
    An adapter for "tiny" detectors that output a single regression vector
    per image, like [obj_logit, cx, cy, w, h].
    """
    def __init__(self, stride: float = 1.0, prior_xy: Tuple[float, float] = (0.0, 0.0)):
        self.stride = stride
        self.prior_xy = prior_xy

    def prepare(self, model: torch.nn.Module) -> AdapterContext:
        """Prepares context by extracting num_classes from the model."""
        try:
            # Standard YOLOX models have this structure
            num_classes = model.head.num_classes
        except AttributeError:
            # Fallback for models that don't follow the convention
            num_classes = 1
            print(f"Warning: Could not find `model.head.num_classes`. Defaulting to `num_classes=1`.")

        return AdapterContext(num_classes=num_classes, stride=self.stride, prior_xy=self.prior_xy)

    def __call__(self, outputs: torch.Tensor, context: AdapterContext) -> Tuple[Optional[List[torch.Tensor]], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Converts TinyRegressor outputs [B, 1, 5] to raw_preds list + priors/strides.
        """
        if outputs is None or not isinstance(outputs, torch.Tensor) or outputs.numel() == 0:
            return None, None, None

        if outputs.ndim != 3 or outputs.shape[1:] != (1, 5):
            raise ValueError(f"TinyDetectorAdapter expects outputs of shape [B, 1, 5], but got {outputs.shape}")

        B = outputs.shape[0]
        device = outputs.device
        dtype = outputs.dtype
        
        num_classes = context.num_classes
        stride = context.stride
        prior_x, prior_y = context.prior_xy

        obj = outputs[:, 0, 0:1]
        cx = outputs[:, 0, 1:2]
        cy = outputs[:, 0, 2:3]
        w = outputs[:, 0, 3:4]
        h = outputs[:, 0, 4:5]

        eps = 1e-6
        w_clamped = torch.clamp(w, min=eps)
        h_clamped = torch.clamp(h, min=eps)

        reg_x = (cx / stride) - prior_x
        reg_y = (cy / stride) - prior_y
        reg_w = torch.log(w_clamped / stride)
        reg_h = torch.log(h_clamped / stride)

        cls_logits = torch.full((B, num_classes), 10.0, device=device, dtype=dtype)

        channels = torch.cat([reg_x, reg_y, reg_w, reg_h, obj, cls_logits], dim=1)
        
        preds = channels.unsqueeze(-1).unsqueeze(-1)

        preds_list = [preds]
        priors = torch.tensor([[prior_x, prior_y]], device=device, dtype=dtype)
        strides = torch.tensor([[stride]], device=device, dtype=dtype)

        return preds_list, priors, strides
