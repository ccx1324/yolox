import torch
import torch.nn as nn
from .layers import BaseConv, DWconv
from .pafpn import YOLOPAFPN

class YOLOHeads(nn.Module):
    def __init__(self, num_classes, width=1.0, in_channels=[256, 512, 1024], act="SiLu", depthwise=False):
        super().__init__()
        self.num_classes = num_classes
        self.decode_in_inference = True  # for deploy, set to False

        self.stems = nn.ModuleList()
        self.cls_convs = nn.ModuleList()
        self.cls_preds = nn.ModuleList()
        self.reg_convs = nn.ModuleList()
        self.reg_preds = nn.ModuleList()
        self.obj_preds = nn.ModuleList()
        Conv = DWconv if depthwise else BaseConv

        for i in range(len(in_channels)):
            self.stems.append(
                BaseConv(
                    in_channels=in_channels[i], # 使用实际传入的通道数
                    out_channels=int(256 * width),
                    kernel_size=1,
                    stride=1,
                    act=act,
                )
            )
            self.cls_convs.append(
                nn.Sequential(
                    *[
                        Conv(
                            in_channels=int(256 * width),
                            out_channels=int(256 * width),
                            kernel_size=3,
                            stride=1,
                            act=act,
                        ),
                        Conv(
                            in_channels=int(256 * width),
                            out_channels=int(256 * width),
                            kernel_size=3,
                            stride=1,
                            act=act,
                        ),
                    ]
                )
            )
            self.reg_convs.append(
                nn.Sequential(
                    *[
                        Conv(
                            in_channels=int(256 * width),
                            out_channels=int(256 * width),
                            kernel_size=3,
                            stride=1,
                            act=act,
                        ),
                        Conv(
                            in_channels=int(256 * width),
                            out_channels=int(256 * width),
                            kernel_size=3,
                            stride=1,
                            act=act,
                        ),
                    ]
                )
            )
            self.cls_preds.append(
                nn.Conv2d(
                    in_channels=int(256 * width),
                    out_channels=self.num_classes,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                )
            )
            self.reg_preds.append(
                nn.Conv2d(
                    in_channels=int(256 * width),
                    out_channels=4,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                )
            )
            self.obj_preds.append(
                nn.Conv2d(
                    in_channels=int(256 * width),
                    out_channels=1,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                )
            )

    def create_priors(self, inputs, device):
        priors, strides = [], []
        strides_values = [8, 16, 32]

        for i, (stride, featmap) in enumerate(zip(strides_values, inputs)):
            h, w = featmap.shape[2:]
            grid_y, grid_x = torch.meshgrid(
                torch.arange(h, device=device, dtype=torch.float),
                torch.arange(w, device=device, dtype=torch.float),
                indexing='ij'
            )
            grid = torch.stack((grid_x.flatten(), grid_y.flatten()), 1)
            
            priors.append(grid)
            strides.append(torch.full((grid.shape[0],), stride, device=device, dtype=torch.float))

        return torch.cat(priors, dim=0), torch.cat(strides, dim=0)

    def forward(self, inputs):
        # ---------------------------------------------------#
        #   inputs输入
        #   P3_out: [batch_size, 256, 80, 80]
        #   P4_out: [batch_size, 512, 40, 40]
        #   P5_out: [batch_size, 1024, 20, 20]
        # ---------------------------------------------------#
        outputs = []
        for i in range(len(inputs)):
            # ---------------------------------------------------#
            #   对输入进来的有效特征层，进行一次卷积，调整通道数
            # ---------------------------------------------------#
            stem = self.stems[i](inputs[i])

            # ---------------------------------------------------#
            #   对获取到的特征进行分类预测和回归预测
            #   cls_feat: [batch_size, 256, 80, 80] -> [batch_size, 256, 20, 20]
            #   reg_feat: [batch_size, 256, 80, 80] -> [batch_size, 256, 20, 20]
            # ---------------------------------------------------#
            cls_feat = self.cls_convs[i](stem)
            reg_feat = self.reg_convs[i](stem)

            # ---------------------------------------------------#
            #   cls_pred: [batch_size, num_classes, 80, 80] -> [batch_size, num_classes, 20, 20]
            #   reg_pred: [batch_size, 4, 80, 80] -> [batch_size, 4, 20, 20]
            #   obj_pred: [batch_size, 1, 80, 80] -> [batch_size, 1, 20, 20]
            # ---------------------------------------------------#
            cls_pred = self.cls_preds[i](cls_feat)
            reg_pred = self.reg_preds[i](reg_feat)
            obj_pred = self.obj_preds[i](reg_feat)

            output = torch.cat([reg_pred, obj_pred, cls_pred], 1)
            outputs.append(output)
        return outputs

class YOLOBody(nn.Module):
    """
    YOLOX 网络主体，整合主干网络(PAFPN)和检测头
    """
    def __init__(self, num_classes=20, phi='s'):
        super().__init__()
        
        depth_dict = {'nano': 0.33, 'tiny': 0.33, 's': 0.33, 'm': 0.67, 'l': 1.0, 'x': 1.33}
        width_dict = {'nano': 0.25, 'tiny': 0.375, 's': 0.50, 'm': 0.75, 'l': 1.0, 'x': 1.25}
        
        depth, width = depth_dict[phi], width_dict[phi]
        depthwise = phi == 'nano'
        act = "SiLu"

        # 主干网络 YOLOPAFPN 的输入通道数是固定的
        self.backbone = YOLOPAFPN(width=width, depth=depth, depthwise=depthwise, act=act)
        
        # 检测头的输入通道数由 YOLOPAFPN 的输出决定
        # YOLOPAFPN 输出的通道数是 [256, 512, 1024] 按照 width 缩放
        in_channels = [int(c * width) for c in [256, 512, 1024]]
        self.head = YOLOHeads(num_classes, width, in_channels=in_channels, act=act, depthwise=depthwise)

    def forward(self, x):
        fpn_outs = self.backbone(x)
        outputs = self.head(fpn_outs)
        return outputs