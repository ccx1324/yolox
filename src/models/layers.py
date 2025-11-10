import torch 
import torch.nn as nn
import torch.nn.functional as F

class SiLu(nn.Module):
    """
        SiLu激活函数，Sigmoid Linear Unit
        返回更加平滑的激活值
        公式：f(x) = x * sigmoid(x)
    """
    def forward(self, x):
        return x * torch.sigmoid(x)
    

class BaseConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1,bias=False, act = "SiLu"):
        super().__init__()
        # padding计算目的是为了保持输入和输出的大小一致
        padding = (kernel_size - 1) // 2
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=bias)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = self._get_activation(act, inplace=True)
        # self.act = SiLu(inplace=True) if act == "SiLu" else nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

    def _get_activation(self, act, inplace=True):
        if act.lower() == "silu":
            return SiLu()
        elif act.lower() == "relu":
            return nn.ReLU(inplace=inplace)
        else:
            raise ValueError(f"Unsupported activation type: {act}")

    def fuseforward(self, x):
        return self.act(self.conv(x))

class DWconv(nn.Module):
    """
    深度可分离卷积 (Depthwise Separable Convolution)
    将标准卷积分解为深度卷积(Depthwise)和逐点卷积(Pointwise)两步操作
    大幅减少计算量和参数量，适合移动设备和边缘计算
    
    参数:
        in_channels (int): 输入通道数
        out_channels (int): 输出通道数
        kernel_size (int): 卷积核大小
        stride (int): 步长
        act (str): 激活函数类型
    """
    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1, act="SiLu"):
        super().__init__()
        # 计算padding以保持特征图大小
        padding = (kernel_size - 1) // 2
        
        # 第一步：深度卷积 - 对每个输入通道单独应用卷积
        self.dw_conv = nn.Conv2d(
            in_channels, 
            in_channels, 
            kernel_size=kernel_size, 
            stride=stride, 
            padding=padding, 
            groups=in_channels, # 关键参数：分组卷积，每个通道一组
            bias=False
        )
        self.bn1 = nn.BatchNorm2d(in_channels)
        
        # 第二步：逐点卷积 - 使用1x1卷积混合通道信息
        self.pw_conv = nn.Conv2d(
            in_channels, 
            out_channels, 
            kernel_size=1, 
            stride=1, 
            padding=0, 
            bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        # 激活函数
        if act == "SiLu":
            self.act = SiLu()
        elif act == "ReLU":
            self.act = nn.ReLU(inplace=True)
        else:
            raise ValueError(f"不支持的激活函数: {act}")

    def forward(self, x):
        # 深度卷积 + BN + 激活
        x = self.act(self.bn1(self.dw_conv(x)))
        # 逐点卷积 + BN + 激活
        x = self.act(self.bn2(self.pw_conv(x)))
        return x


class Focus(nn.Module):
    """
        Focus是一个特殊的卷积块，主要用于YOLOv5模型中
        将输入图像的四分拼接在一起，形成一个新的特征图
        减少了特征图的大小，同时增加了通道数
        top_left,    top_right,
        bottom_left, bottom_right
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, act="SiLu"):
        super().__init__()
        self.conv = BaseConv(in_channels*4, out_channels , kernel_size=kernel_size, stride=1, act=act)
    
    def forward(self, x):
        # x (B, C, H, W) 
        self.top_left     =  x[:, :, ::2, ::2]
        self.top_right    =  x[:, :, ::2, 1::2]
        self.bottom_left  =  x[:, :, 1::2, ::2]
        self.bottom_right =  x[:, :, 1::2, 1::2]
        # 缩小面积，扩展通道数
        x = torch.cat((self.top_left, self.top_right, self.bottom_left, self.bottom_right), dim=1)
        # x (B, 4*C, H/2, W/2)
        return self.conv(x)

    
class SPPBottleneck(nn.Module):
    """
        SPPBottleneck是一个特殊的卷积块，包含一个1x1卷积和多个不同大小的最大池化层
        作用为扩大感受野，提取不同尺度的特征
        拼接时注意还有一个未池化的特征图，所以拼接后的通道数为len(kernels)+1
        1. conv1: 1x1卷积，改变通道数，hidden_channels用于减少计算量
        2. m: 最大池化层，使用不同大小的卷积核进行池化操作
        3. conv2: 1x1卷积，将多个池化后的特征图拼接在一起，输出通道数为out_channels
    """
    def __init__(self, in_channels, out_channels, kernels = (5, 9 ,13), activations = "SiLu"):
        super().__init__()
        hidden_channels = out_channels // 2
        self.conv1 = BaseConv(in_channels, hidden_channels, kernel_size=1, stride=1, act=activations)
        # padding = k//2 是为了保持输入和输出的大小一致
        self.m = nn.ModuleList([nn.MaxPool2d(kernel_size=k, stride=1, padding=k//2) for k in kernels])
        conv2_channels = int(len(kernels)+1)*hidden_channels
        self.conv2 = BaseConv(conv2_channels, out_channels, kernel_size=1, stride=1, act=activations)
        
    def forward(self, x):
        # x (B, C, H, W)
        x = self.conv1(x)
        x = torch.cat([x] + [m(x) for m in self.m], dim=1)
        # x (B, C, H, W) + (B, C, H, W) * len(kernels)
        x = self.conv2(x)
        return x




    

class Bottleneck(nn.Module):
    """
        一个小的残差结构，包含两个卷积层和一个shortcut连接
        1. conv1: 1x1卷积，改变通道数，hidden_channels用于减少计算量
        2. conv2: 3x3卷积，
        3. shortcut: 如果输入和输出的通道数相同，则使用shortcut连接，否则不使用
        两个卷积均保持输入和输出的大小一致
        4. expansion: 用于缩放通道数的比例，默认0.5表示缩放一半的通道数
        5. depthwise: 是否使用深度可分离卷积，默认False表示使用普通卷积
        6. act: 激活函数，默认使用SiLu激活函数
    """
    def __init__(self, in_channels, out_channels, shortcut=True, expansion = 0.5, depthwise = False, act = "SiLu"):
        super().__init__()
        #    shortcut 表示是否使用shortcut连接
        #    expansion 表示缩放的比例，默认0.5表示缩放一半的通道数
        Conv = DWconv if depthwise else BaseConv
        hidden_channels = int(out_channels * expansion)
        self.conv1 = BaseConv(in_channels,hidden_channels, kernel_size=1, stride=1, act=act)
        self.conv2 = Conv(hidden_channels, out_channels, kernel_size=3, stride=1, act=act)
        Conv = DWconv if depthwise else BaseConv
        self.use_add = shortcut and in_channels == out_channels
    
    def forward(self, x):
        # x (B, C, H, W)
        input = x
        y = self.conv2(self.conv1(x))
        if self.use_add:
            y += input
        return self.conv2(self.conv1(x))


class CSPLayer(nn.Module):
    """
        CSPNet的一个重要组成部分，主要用于分离特征图
        相当于一个大型的残差块，包含两个分支
        
        module_list: 包含多个Bottleneck模块
        x_1 : 主干部分,使用多个Bottleneck模块进行处理
        x_2 : 残差部分
        x : 将两个分支的输出拼接在一起
    """
    def __init__(self, in_channels, out_channels, n = 1, shortcut = True, expasion = 0.5, depthwise = False, act = "SiLu"):
        super().__init__()
        hidden_channels = int(out_channels * expasion)
        self.conv1 = BaseConv(in_channels, hidden_channels, kernel_size=1, stride=1, act=act)
        self.conv2 = BaseConv(in_channels, hidden_channels, kernel_size=1, stride=1, act=act)
        self.conv3 = BaseConv(2 * hidden_channels, out_channels, kernel_size=1, stride=1, act=act)
        module_list = [Bottleneck(hidden_channels, hidden_channels, shortcut=shortcut, expansion = 1.0, depthwise=depthwise, act=act) for _ in range(n)]
        self.m = nn.Sequential(*module_list)
        
    def forward(self, x):
        x_1 = self.conv1(x)
        x_2 = self.conv2(x)
        x_1 = self.m(x_1)
        x = torch.cat((x_1, x_2), dim=1)
        x = self.conv3(x)
        return x