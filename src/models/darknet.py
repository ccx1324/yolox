import torch
import torch.nn as nn
from .layers import BaseConv, CSPLayer, DWconv, Focus, SPPBottleneck

class CSPDarknet(nn.Module):
    """
        输入图片大小为640x640，通道数为3
        out_features: 需要输出的特征图的名称
        wid_mul: 通道数的缩放比例
        dep_mul: 深度的缩放比例 CSP中Bottleneck的数量
    """
    def __init__(self, dep_mul, wid_mul, out_features = ("dark3", "dark4", "dark5"), depthwise = False, act = "SiLu"):
        super().__init__()
        self.out_features = out_features
        base_channels = int(wid_mul*64)
        base_depth = max(round(dep_mul * 3), 1)
        
        Conv = DWconv if depthwise else BaseConv
        # (B, 3, 640, 640) -> (B, 64, 320, 320)
        self.stem = Focus(3, base_channels, kernel_size=3 ,act=act)
        
        self.dark2 = nn.Sequential(
            # (B, 64, 320, 320) -> (B, 128, 160, 160)
            Conv(base_channels, base_channels * 2, kernel_size=3, stride=2, act=act),
            # (B, 128, 160, 160) -> (B, 128, 160, 160)
            CSPLayer(base_channels * 2, base_channels * 2, n=base_depth,depthwise=depthwise, act=act)
        )
        
        self.dark3 = nn.Sequential(
            # (B, 128, 160, 160) -> (B, 256, 80, 80)
            Conv(base_channels * 2, base_channels * 4, kernel_size=3, stride=2, act=act),
            # (B, 256, 80, 80) -> (B, 256, 80, 80)
            CSPLayer(base_channels * 4, base_channels * 4, n=base_depth * 3, depthwise=depthwise, act=act)
        )
        
        self.dark4 = nn.Sequential(
            # (B, 256, 80, 80) -> (B, 512, 40, 40)
            Conv(base_channels * 4, base_channels * 8, kernel_size=3, stride=2, act=act),
            # (B, 512, 40, 40) -> (B, 512, 40, 40)
            CSPLayer(base_channels * 8, base_channels * 8, n=base_depth * 3, depthwise=depthwise, act=act)
        )
        
        self.dark5 = nn.Sequential(
            # (B, 512, 40, 40) -> (B, 1024, 20, 20)
            Conv(base_channels * 8, base_channels * 16, kernel_size=3, stride=2, act=act),
            # (B, 1024, 20, 20) -> (B, 1024, 20, 20)
            SPPBottleneck(base_channels * 16, base_channels * 16, kernels=(5, 9, 13), activations=act),
            # (B, 1024, 20, 20) -> (B, 1024, 20, 20)
            CSPLayer(base_channels * 16, base_channels * 16, n=base_depth * 3, depthwise=depthwise, act=act)
        )
    
    def forward(self, x):
        # x (B, 3, 640, 640)
        outputs = {}
        x = self.stem(x)          # (B, 64, 320, 320)
        outputs["stem"] = x
        x = self.dark2(x)        # (B, 128, 160, 160)
        outputs["dark2"] = x
        x = self.dark3(x)        # (B, 256, 80, 80)
        outputs["dark3"] = x
        x = self.dark4(x)        # (B, 512, 40, 40)
        outputs["dark4"] = x
        x = self.dark5(x)        # (B, 1024, 20, 20)
        outputs["dark5"] = x
        return {k : v for k, v in outputs.items() if k in self.out_features}
