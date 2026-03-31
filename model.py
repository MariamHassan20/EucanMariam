import torch
import torch.nn as nn
import torch.nn.functional as F

class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample:
            identity = self.downsample(x)
        out += identity
        return self.relu(out)

class ResNetV2(nn.Module):
    def __init__(self, in_channels=1, layers=[2,2,2,2,2], base_filters=16):
        super().__init__()
        filters = [base_filters * (2**i) for i in range(5)]
        self.stem = nn.Conv2d(in_channels, filters[0], 7, 2, 3, bias=False)
        self.bn = nn.BatchNorm2d(filters[0])
        self.relu = nn.ReLU(inplace=True)
        self.blocks = nn.ModuleList()
        in_c = filters[0]
        for i, num_blocks in enumerate(layers):
            out_c = filters[i]
            stride = 2 if i > 0 else 1
            for j in range(num_blocks):
                self.blocks.append(BasicBlock(in_c, out_c, stride if j==0 else 1))
                in_c = out_c
    def forward(self, x):
        x = self.relu(self.bn(self.stem(x)))
        for block in self.blocks:
            x = block(x)
        return x

class SpatialAttentionGate(nn.Module):
    def __init__(self, in_channels=2):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 16, 3, 1, 1)
        self.bn1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 2, 1)
    def forward(self, x):
        x = F.gelu(self.bn1(self.conv1(x)))
        x = torch.sigmoid(self.conv2(x))
        return x

class GLAMAttentionModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.backbone = ResNetV2(1)
        self.attn = SpatialAttentionGate(2)
        self.classifier = nn.Conv2d(2, 2, 1)
        self.pool = nn.AdaptiveAvgPool2d(1)
    def forward(self, x):
        feats = self.backbone(x)
        # Simulate CAMs: two channels
        cams = self.classifier(feats)
        attn = self.attn(cams)
        cams = cams * attn
        pooled = self.pool(cams).flatten(1)
        return pooled

def build_model(cfg):
    return GLAMAttentionModel(cfg)
