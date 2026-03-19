"""
EfficientNet-B2 主干网络
使用 timm 库加载预训练 EfficientNet-B2，提取多尺度特征
并通过通道适配层将特征通道数映射到 YOLO 标准通道
"""

import torch
import torch.nn as nn

try:
    import timm
except ImportError:
    raise ImportError("请安装 timm: pip install timm")


class EfficientNetBackbone(nn.Module):
    """EfficientNet-B2 主干网络

    从 EfficientNet-B2 中提取三级特征图:
    - P3 (stride=8):  低级特征，用于小目标检测
    - P4 (stride=16): 中级特征，用于中等目标检测
    - P5 (stride=32): 高级特征，用于大目标检测

    通过 1x1 卷积将各级通道数适配到 YOLO 标准:
    P3 -> out_channels[0], P4 -> out_channels[1], P5 -> out_channels[2]

    Args:
        model_name: timm 模型名称，默认 'efficientnet_b2'
        pretrained: 是否加载预训练权重
        out_channels: 三级输出通道数，默认 (256, 512, 1024)
    """

    def __init__(self, model_name="efficientnet_b2", pretrained=True,
                 out_channels=(256, 512, 1024)):
        super().__init__()
        self.out_channels = out_channels

        # 创建 EfficientNet 特征提取器
        # out_indices=[2, 3, 4] 分别对应 stride=8, 16, 32 的特征图
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=[2, 3, 4],
        )

        # 动态获取 EfficientNet 各级输出通道数
        feature_info = self.backbone.feature_info
        in_channels = [feature_info[i]["num_chs"] for i in [2, 3, 4]]

        # 通道适配层: 1x1 Conv + BN + SiLU
        self.adapt_p3 = self._make_adapt_layer(in_channels[0], out_channels[0])
        self.adapt_p4 = self._make_adapt_layer(in_channels[1], out_channels[1])
        self.adapt_p5 = self._make_adapt_layer(in_channels[2], out_channels[2])

    @staticmethod
    def _make_adapt_layer(in_ch, out_ch):
        """创建通道适配层"""
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        """
        Args:
            x: 输入张量 [B, 3, H, W]

        Returns:
            tuple: (p3, p4, p5) 三级特征图
                p3: [B, out_channels[0], H/8, W/8]
                p4: [B, out_channels[1], H/16, W/16]
                p5: [B, out_channels[2], H/32, W/32]
        """
        features = self.backbone(x)  # 返回三级特征
        p3 = self.adapt_p3(features[0])
        p4 = self.adapt_p4(features[1])
        p5 = self.adapt_p5(features[2])
        return p3, p4, p5
