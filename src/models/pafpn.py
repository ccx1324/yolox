import torch
import torch.nn as nn
from .darknet import CSPDarknet
from .layers import CSPLayer, DWconv, BaseConv

class YOLOPAFPN(nn.Module):
    def __init__(self, width = 1, depth = 1, in_features = ["dark3", "dark4", "dark5"], in_channels = [256, 512, 1024], depthwise=False, act = "SiLu"):
        super().__init__()
        Conv = DWconv if depthwise else BaseConv
        self.in_features = in_features
        self.in_channels = in_channels
        # (B, 3, 640, 640) -> (B, 256, 80, 80), (B, 512, 40, 40), (B, 1024, 20, 20)
        self.backbone = CSPDarknet(depth, width, in_features, depthwise, act)

        self.out_channels = [
            int(in_channels[0] * width),
            int(in_channels[1] * width),
            int(in_channels[2] * width),
        ]
        
        # (B, 1024, 20, 20) -> (B, 512, 20, 20)
        self.reudce_conv0 = Conv(int(in_channels[2]*width), int(in_channels[1]*width), kernel_size=1, stride=1, act=act)# 会用于下采样的concat
    
        # upsample: (B, 512, 20, 20) -> (B, 512, 40, 40)
        # concat:   (B, 512, 40, 40) + (B, 512, 40, 40) 
        # CSP:      (B, 1024, 40, 40) -> (B, 512, 40, 40)
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")# 上采样，采用最近邻插值
        self.C3_p4 = CSPLayer(int(2 * in_channels[1]*width), int(in_channels[1]*width), n=round(3*depth), depthwise=depthwise, act=act)
        
        # (B, 512, 40, 40) -> (B, 256, 40, 40)
        # 向上的第二次卷积，会用与下采样的concat
        self.reduce_conv1 = Conv(int(in_channels[1]*width), int(in_channels[0]*width), kernel_size=1, stride=1, act=act)
        
        # upsample: (B, 256, 40, 40) -> (B, 256, 80, 80)
        # concat:   (B, 256, 80, 80) + (B, 256, 80, 80) -> (B, 512, 80, 80)
        # CSP:      (B, 512, 80, 80) -> (B, 256, 80, 80)
        self.C3_p3 = CSPLayer(int(2 * in_channels[0]*width), int(in_channels[0]*width), n=round(3*depth), depthwise=depthwise, act=act)
        
        # downsample:(B, 256, 80, 80) -> (B, 256, 40, 40)
        # concat:    (B, 256, 40, 40) + (B, 256, 40, 40) -> (B, 512, 40, 40)
        # CSP:       (B, 512, 40, 40) -> (B, 512, 40, 40)
        self.downsample1 = Conv(int(in_channels[0]*width), int(in_channels[0]*width), kernel_size=3, stride=2, act=act)
        self.C3_n3 = CSPLayer(int(in_channels[1]*width), int(in_channels[1]*width), n=round(3*depth), depthwise=depthwise, act=act)
        
        # downsample:(B, 512, 40, 40) -> (B, 512, 20, 20)
        # concat:    (B, 512, 20, 20) + (B, 512, 20, 20) -> (B, 1024, 20, 20)
        # CSP:       (B, 1024, 20, 20) -> (B, 1024, 20, 20)
        self.downsample2 = Conv(int(in_channels[1]*width), int(in_channels[1]*width), kernel_size=3, stride=2, act=act)
        self.C3_n4 = CSPLayer(int(in_channels[2]*width), int(in_channels[2]*width), n=round(3*depth), depthwise=depthwise, act=act)
        
    def _resize_to_match(self, x, target):
        """
        调整x的空间尺寸以匹配target的空间尺寸
        
        Args:
            x: 要调整尺寸的张量 (B, C, H, W)
            target: 目标张量 (B, C, H, W)
        
        Returns:
            调整后的张量，空间尺寸与target匹配
        """
        if x.shape[-2:] != target.shape[-2:]:
            # 使用双线性插值调整尺寸
            x = torch.nn.functional.interpolate(
                x, 
                size=target.shape[-2:], 
                mode='bilinear', 
                align_corners=False
            )
        return x
    
    def forward(self, x):
        # x : (B, 3, 640, 640)
        # out_features : (B, 256, 80, 80), (B, 512, 40, 40), (B, 1024, 20, 20)
        out_features = self.backbone.forward(x)
        [feat1, feat2, feat3] = [out_features[i] for i in self.in_features]
        
        # 最终 P3_out(B, 256, 80, 80), P4_out(B, 512, 40, 40), P5_out(B, 1024, 20, 20)
        P5 = self.reudce_conv0(feat3)
        P5_upsample = self.upsample(P5)
        # 自适应调整尺寸以匹配feat2
        P5_upsample = self._resize_to_match(P5_upsample, feat2)
        P5_upsample = torch.cat((P5_upsample, feat2), dim=1)
        P5_upsample = self.C3_p4(P5_upsample)
        
        P4 = self.reduce_conv1(P5_upsample)
        P4_upsample = self.upsample(P4)
        # 自适应调整尺寸以匹配feat1
        P4_upsample = self._resize_to_match(P4_upsample, feat1)
        P4_upsample = torch.cat((P4_upsample, feat1), dim=1)
        P3_out = self.C3_p3(P4_upsample)
        
        P3_dowmsample = self.downsample1(P3_out)
        # 自适应调整尺寸以匹配P4
        P3_dowmsample = self._resize_to_match(P3_dowmsample, P4)
        P3_dowmsample = torch.cat((P3_dowmsample, P4), dim=1)
        P4_out = self.C3_n3(P3_dowmsample)
        
        P4_dowmsample = self.downsample2(P4_out)
        # 自适应调整尺寸以匹配P5
        P4_dowmsample = self._resize_to_match(P4_dowmsample, P5)
        P4_dowmsample = torch.cat((P4_dowmsample, P5), dim=1)
        P5_out = self.C3_n4(P4_dowmsample)
        
        return (P3_out, P4_out, P5_out)