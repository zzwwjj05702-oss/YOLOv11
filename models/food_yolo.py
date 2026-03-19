"""
FoodYOLO - 完整食材检测模型
组装 EfficientNet-B2 backbone + CBAM 注意力 + Swin Transformer + FPN-PAN Neck + Detect Head

架构数据流:
Input (3x640x640)
  -> EfficientNet-B2 -> P3(256), P4(512), P5(1024)
  -> CBAM on P3/P4/P5
  -> P5 -> SPPF -> SwinTransformerBlock -> P5'
  -> FPN Top-Down: P5'->Up+Cat(P4)->C3k2->F4; F4->Up+Cat(P3)->C3k2->F3
  -> PAN Bottom-Up: F3->Conv+Cat(F4)->C3k2+CBAM->N4; N4->Conv+Cat(P5')->C3k2+CBAM->N5
  -> Detect Head: [F3(256), N4(512), N5(1024)] -> predictions
"""

import torch
import torch.nn as nn
import math

from .backbone import EfficientNetBackbone
from .attention import CBAM
from .transformer_blocks import SwinTransformerBlock


class ConvBNSiLU(nn.Module):
    """标准卷积块: Conv + BN + SiLU"""

    def __init__(self, in_ch, out_ch, kernel_size=1, stride=1, padding=None):
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class Bottleneck(nn.Module):
    """瓶颈块: 1x1 降维 -> 3x3 卷积 -> 残差连接"""

    def __init__(self, in_ch, out_ch, shortcut=True, e=0.5):
        super().__init__()
        mid_ch = int(out_ch * e)
        self.cv1 = ConvBNSiLU(in_ch, mid_ch, 1)
        self.cv2 = ConvBNSiLU(mid_ch, out_ch, 3)
        self.add = shortcut and in_ch == out_ch

    def forward(self, x):
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class C3k2(nn.Module):
    """C3k2 模块: 类似 CSP 结构，使用两路并行 + 拼接

    Args:
        in_ch: 输入通道数
        out_ch: 输出通道数
        n: Bottleneck 重复次数
        shortcut: 是否使用残差连接
    """

    def __init__(self, in_ch, out_ch, n=2, shortcut=True):
        super().__init__()
        mid_ch = out_ch // 2
        self.cv1 = ConvBNSiLU(in_ch, 2 * mid_ch, 1)
        self.cv2 = ConvBNSiLU(2 * mid_ch + n * mid_ch, out_ch, 1)
        self.bottlenecks = nn.ModuleList(
            Bottleneck(mid_ch, mid_ch, shortcut) for _ in range(n)
        )

    def forward(self, x):
        x = self.cv1(x)
        chunks = x.chunk(2, dim=1)
        y = [chunks[0], chunks[1]]
        for bn in self.bottlenecks:
            y.append(bn(y[-1]))
        return self.cv2(torch.cat(y, dim=1))


class SPPF(nn.Module):
    """Spatial Pyramid Pooling - Fast
    使用连续的小核池化替代多核并行池化，提高效率

    Args:
        in_ch: 输入通道数
        out_ch: 输出通道数
        k: 池化核大小
    """

    def __init__(self, in_ch, out_ch, k=5):
        super().__init__()
        mid_ch = in_ch // 2
        self.cv1 = ConvBNSiLU(in_ch, mid_ch, 1)
        self.cv2 = ConvBNSiLU(mid_ch * 4, out_ch, 1)
        self.pool = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)

    def forward(self, x):
        x = self.cv1(x)
        y1 = self.pool(x)
        y2 = self.pool(y1)
        y3 = self.pool(y2)
        return self.cv2(torch.cat([x, y1, y2, y3], dim=1))


class DetectHead(nn.Module):
    """检测头 - 解耦式输出 (Decoupled Head)
    分别预测分类和回归

    Args:
        nc: 类别数
        ch: 各级特征通道数 tuple, 如 (256, 512, 1024)
        reg_max: DFL 回归最大值
    """

    def __init__(self, nc, ch=(256, 512, 1024), reg_max=16):
        super().__init__()
        self.nc = nc
        self.nl = len(ch)  # 检测层数
        self.reg_max = reg_max
        self.no = nc + reg_max * 4  # 每个 anchor 的输出数

        # 为每级特征创建独立的分类和回归分支
        self.cls_convs = nn.ModuleList()
        self.reg_convs = nn.ModuleList()
        self.cls_preds = nn.ModuleList()
        self.reg_preds = nn.ModuleList()

        for c in ch:
            self.cls_convs.append(nn.Sequential(
                ConvBNSiLU(c, c, 3),
                ConvBNSiLU(c, c, 3),
            ))
            self.reg_convs.append(nn.Sequential(
                ConvBNSiLU(c, c, 3),
                ConvBNSiLU(c, c, 3),
            ))
            self.cls_preds.append(nn.Conv2d(c, nc, 1))
            self.reg_preds.append(nn.Conv2d(c, reg_max * 4, 1))

        self.stride = None  # 在模型初始化时设置
        self._initialize_biases()

    def _initialize_biases(self):
        """初始化检测头的偏置 (使初始 sigmoid 输出接近 0.01, 抑制负样本损失)"""
        for cls_pred in self.cls_preds:
            nn.init.constant_(cls_pred.bias, -math.log((1 - 0.01) / 0.01))

    def forward(self, features):
        """
        Args:
            features: list of tensors, [F3, N4, N5]

        Returns:
            训练模式: (cls_outputs, reg_outputs, raw_outputs)
            推理模式: (decoded_boxes_and_scores,)
        """
        cls_outputs = []
        reg_outputs = []

        for i, feat in enumerate(features):
            cls_feat = self.cls_convs[i](feat)
            reg_feat = self.reg_convs[i](feat)
            cls_out = self.cls_preds[i](cls_feat)
            reg_out = self.reg_preds[i](reg_feat)
            cls_outputs.append(cls_out)
            reg_outputs.append(reg_out)

        return cls_outputs, reg_outputs


class FoodYOLO(nn.Module):
    """FoodYOLO - 基于 YOLOv11 改进的食材检测模型

    改进点:
    1. EfficientNet-B2 替代原始 backbone (内置 SE 注意力)
    2. CBAM 注意力机制增强多尺度特征
    3. Swin Transformer 替代 C2PSA，增强全局建模
    4. WIoU + Varifocal Loss 改进损失函数

    Args:
        nc: 类别数
        backbone_name: EfficientNet 模型名称
        pretrained: 是否加载预训练权重
        reg_max: DFL 回归最大值
    """

    def __init__(self, nc=20, backbone_name="efficientnet_b2",
                 pretrained=True, reg_max=16):
        super().__init__()
        self.nc = nc
        self.reg_max = reg_max

        # ===== Backbone =====
        self.backbone = EfficientNetBackbone(
            model_name=backbone_name,
            pretrained=pretrained,
            out_channels=(256, 512, 1024),
        )

        # ===== CBAM on Backbone outputs =====
        self.cbam_p3 = CBAM(256)
        self.cbam_p4 = CBAM(512)
        self.cbam_p5 = CBAM(1024)

        # ===== SPPF + Swin Transformer (on P5) =====
        self.sppf = SPPF(1024, 1024, k=5)
        self.transformer = SwinTransformerBlock(
            dim=1024, num_heads=8, depth=2, window_size=7, mlp_ratio=4.0
        )

        # ===== FPN Top-Down (自顶向下路径) =====
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")
        self.fpn_lateral_p4 = ConvBNSiLU(1024, 512, 1)  # 降通道
        self.fpn_c3k2_1 = C3k2(1024, 512, n=2)  # Cat(P5_up, P4) -> 1024 -> 512
        self.fpn_lateral_p3 = ConvBNSiLU(512, 256, 1)  # 降通道
        self.fpn_c3k2_2 = C3k2(512, 256, n=2)  # Cat(F4_up, P3) -> 512 -> 256

        # ===== PAN Bottom-Up (自底向上路径) =====
        self.pan_downsample_1 = ConvBNSiLU(256, 256, 3, stride=2)
        self.pan_c3k2_1 = C3k2(768, 512, n=2)  # Cat(F3_down, F4) -> 768 -> 512
        self.pan_cbam_1 = CBAM(512)

        self.pan_downsample_2 = ConvBNSiLU(512, 512, 3, stride=2)
        self.pan_c3k2_2 = C3k2(1536, 1024, n=2)  # Cat(N4_down, P5') -> 1536 -> 1024
        self.pan_cbam_2 = CBAM(1024)

        # ===== Detect Head =====
        self.detect = DetectHead(nc=nc, ch=(256, 512, 1024), reg_max=reg_max)

        # 计算 stride
        self._compute_stride()

    def _compute_stride(self):
        """计算各检测层的 stride"""
        self.detect.stride = torch.tensor([8.0, 16.0, 32.0])

    def forward(self, x):
        """
        Args:
            x: 输入图像 [B, 3, H, W]

        Returns:
            cls_outputs: list of [B, nc, Hi, Wi] 分类预测
            reg_outputs: list of [B, reg_max*4, Hi, Wi] 回归预测
        """
        # ===== Backbone =====
        p3, p4, p5 = self.backbone(x)

        # ===== CBAM 注意力增强 =====
        p3 = self.cbam_p3(p3)
        p4 = self.cbam_p4(p4)
        p5 = self.cbam_p5(p5)

        # ===== SPPF + Swin Transformer =====
        p5_prime = self.sppf(p5)
        p5_prime = self.transformer(p5_prime)

        # ===== FPN Top-Down =====
        p5_up = self.upsample(self.fpn_lateral_p4(p5_prime))
        f4 = self.fpn_c3k2_1(torch.cat([p5_up, p4], dim=1))

        f4_up = self.upsample(self.fpn_lateral_p3(f4))
        f3 = self.fpn_c3k2_2(torch.cat([f4_up, p3], dim=1))

        # ===== PAN Bottom-Up =====
        f3_down = self.pan_downsample_1(f3)
        n4 = self.pan_c3k2_1(torch.cat([f3_down, f4], dim=1))
        n4 = self.pan_cbam_1(n4)

        n4_down = self.pan_downsample_2(n4)
        n5 = self.pan_c3k2_2(torch.cat([n4_down, p5_prime], dim=1))
        n5 = self.pan_cbam_2(n5)

        # ===== Detect Head =====
        cls_outputs, reg_outputs = self.detect([f3, n4, n5])
        return cls_outputs, reg_outputs

    def get_model_info(self):
        """获取模型信息"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "model_name": "FoodYOLO",
            "backbone": "EfficientNet-B2",
            "attention": "CBAM + SE (内置)",
            "transformer": "Swin Transformer",
            "loss": "WIoU + Varifocal Loss",
            "nc": self.nc,
            "total_params": total_params,
            "trainable_params": trainable_params,
            "total_params_M": f"{total_params / 1e6:.2f}M",
        }
