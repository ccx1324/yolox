import torch
import torch.nn as nn

from .darknet import CSPDarknet
from .pafpn import YOLOPAFPN
from .yolo_head import YOLOHeads

class YOLOX(nn.Module):
    """
    YOLOX model module. The module list is defined by create_yolox_model function.
    """
    def __init__(self, backbone=None, neck=None, head=None):
        super().__init__()
        self.backbone = backbone
        self.neck = neck
        self.head = head

    def forward(self, x):
        # fpn output content features of [dark3, dark4, dark5]
        fpn_outs = self.backbone(x)
        
        if self.neck is not None:
            fpn_outs = self.neck(fpn_outs)

        outputs = self.head(fpn_outs)

        return outputs
