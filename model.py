# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F

# [AAAI 优化] 开启 CuDNN 基准测试以加速卷积运算
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True

class Swish(nn.Module):
    """
    [AAAI 核心] Swish (SiLU) 激活函数
    f(x) = x * sigmoid(x)
    比 ReLU 更平滑，有助于深层网络的梯度传播，是现代 RL 的 SOTA 选择。
    """
    def forward(self, x):
        return x * torch.sigmoid(x)

class SEBlock(nn.Module):
    """
    [AAAI 核心] Squeeze-and-Excitation Block
    通道注意力机制：让模型学会"看哪里"，自动增强重要特征通道的权重。
    """
    def __init__(self, channel, reduction=16):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        # Squeeze: 全局信息压缩
        y = self.avg_pool(x).view(b, c)
        # Excitation: 学习通道权重
        y = self.fc(y).view(b, c, 1, 1)
        # Scale: 重新加权
        return x * y.expand_as(x)

class ResBlock(nn.Module):
    """
    [AAAI 核心] SE-Residual Block
    集成 SE-Block 和 Swish 的残差块。
    """
    def __init__(self, channels):
        super(ResBlock, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.act1 = Swish()
        
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.act2 = Swish()
        
        # 嵌入注意力机制
        self.se = SEBlock(channels)

    def forward(self, x):
        residual = x
        out = self.act1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        
        # 应用注意力加权
        out = self.se(out)
        
        out += residual
        out = self.act2(out)
        return out

class GobangDualHead(nn.Module):
    """
    AlphaZero 标准双头网络 (SE-ResNet Backend)
    """
    def __init__(self, num_filters=64, num_blocks=5, board_size=15):
        super(GobangDualHead, self).__init__()
        self.board_size = board_size
        
        # === 骨干网络 (Backbone) ===
        # 输入: [batch, 3, 15, 15] (Current, Opponent, Color)
        self.conv_input = nn.Conv2d(3, num_filters, kernel_size=3, padding=1, bias=False)
        self.bn_input = nn.BatchNorm2d(num_filters)
        self.act_input = Swish()
        
        # 残差塔
        self.res_blocks = nn.ModuleList([ResBlock(num_filters) for _ in range(num_blocks)])
        
        # === 策略头 (Policy Head) ===
        self.conv_p = nn.Conv2d(num_filters, 4, kernel_size=1)
        self.bn_p = nn.BatchNorm2d(4)
        self.act_p = Swish()
        self.fc_p = nn.Linear(4 * board_size * board_size, board_size * board_size)
        
        # === 价值头 (Value Head) ===
        self.conv_v = nn.Conv2d(num_filters, 2, kernel_size=1)
        self.bn_v = nn.BatchNorm2d(2)
        self.act_v = Swish()
        self.fc_v1 = nn.Linear(2 * board_size * board_size, 64)
        self.act_v_fc = Swish()
        self.fc_v2 = nn.Linear(64, 1)

    def forward(self, x):
        # Backbone Inference
        out = self.act_input(self.bn_input(self.conv_input(x)))
        for block in self.res_blocks:
            out = block(out)
            
        # Policy Head: 输出落子概率 logits (log_softmax)
        p = self.act_p(self.bn_p(self.conv_p(out)))
        p = p.view(p.size(0), -1)
        p = self.fc_p(p)
        p = F.log_softmax(p, dim=1) # LogSoftmax 用于 NLLLoss / KLDiv
        
        # Value Head: 输出当前胜率 [-1, 1]
        v = self.act_v(self.bn_v(self.conv_v(out)))
        v = v.view(v.size(0), -1)
        v = self.act_v_fc(self.fc_v1(v))
        v = torch.tanh(self.fc_v2(v))
        
        return p, v