
import torch
import torch.nn as nn
from einops import rearrange

class BottleGATE(nn.Module):
    def __init__(self, feature=512,gate_init=0.3):
        super(BottleGATE, self).__init__()
        self.feature = feature  # 每层的通道数
        self.gate = nn.Parameter(torch.full((feature,), gate_init))
        
        # 定义 1x1 卷积层、BatchNorm 和独立的 ReLU 激活函数
        self.conv_layer1 = nn.Conv2d(feature, feature, kernel_size=1)
        self.conv_layer2 = nn.Conv2d(feature, feature, kernel_size=1)
        self.batch_norm_layer = nn.BatchNorm2d(feature)
        self.relu_layer = nn.ReLU(inplace=True)

    def forward(self, x):
        # 转换形状为 [batch_size, channels, height, width]
        #x = self.b_c_h_w(x)

        # 门控机制：生成 mask，根据当前可学习 gate_threshold 筛选
        gate = self.gate.view(1, -1, 1, 1)  # 调整形状以广播到 [batch_size, channels, height, width]
        mask = (x > gate).float()  # 每层有独立的门控阈值
        gated_x = x * mask  # 门控后的输出 B

        # 分别通过 1x1 卷积
        x_conv = self.conv_layer1(x)  # 原始输入 A 的 1x1 卷积
        gated_x_conv = self.conv_layer2(gated_x)  # 门控输出 B 的 1x1 卷积

        # 相加后通过 BatchNorm 和独立的 ReLU
        new_x = self.batch_norm_layer(x_conv + gated_x_conv)
        new_x = self.relu_layer(new_x)

        # 转换形状回 [batch_size, height * width, channels]
        # new_x = self.b_hw_c(new_x)
        return new_x
    def b_c_h_w(self, x):
        return rearrange(x, 'B (H W) C-> B C H W', H=int(x.shape[1] ** 0.5)) 
    def b_hw_c(self, x):
        return rearrange(x, 'B C H W -> B (H W) C')  