"""
Swin Transformer 模块
实现窗口化多头自注意力机制，用于替代部分传统 CNN 卷积层
在 SPPF 之后插入，增强全局特征建模能力
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def window_partition(x, window_size):
    """将特征图划分为不重叠的窗口

    Args:
        x: [B, H, W, C]
        window_size: 窗口大小

    Returns:
        windows: [num_windows * B, window_size, window_size, C]
    """
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows


def window_reverse(windows, window_size, H, W):
    """将窗口还原为特征图

    Args:
        windows: [num_windows * B, window_size, window_size, C]
        window_size: 窗口大小
        H, W: 原始特征图的高宽

    Returns:
        x: [B, H, W, C]
    """
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


class WindowAttention(nn.Module):
    """窗口化多头自注意力 (Window-based Multi-head Self-Attention)

    Args:
        dim: 输入通道数
        window_size: 窗口大小
        num_heads: 注意力头数
    """

    def __init__(self, dim, window_size, num_heads):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        # 相对位置偏置
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) * (2 * window_size - 1), num_heads)
        )
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

        # 计算相对位置索引
        coords_h = torch.arange(self.window_size)
        coords_w = torch.arange(self.window_size)
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"))  # [2, ws, ws]
        coords_flatten = torch.flatten(coords, 1)  # [2, ws*ws]
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # [2, N, N]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # [N, N, 2]
        relative_coords[:, :, 0] += self.window_size - 1
        relative_coords[:, :, 1] += self.window_size - 1
        relative_coords[:, :, 0] *= 2 * self.window_size - 1
        relative_position_index = relative_coords.sum(-1)  # [N, N]
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        """
        Args:
            x: [num_windows * B, N, C] 其中 N = window_size * window_size
        """
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        q = q * self.scale
        attn = q @ k.transpose(-2, -1)

        # 加入相对位置偏置
        relative_position_bias = self.relative_position_bias_table[
            self.relative_position_index.view(-1)
        ].view(N, N, -1)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)

        attn = self.softmax(attn)
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        return x


class SwinTransformerLayer(nn.Module):
    """单层 Swin Transformer

    包含窗口注意力 + FFN (Feed-Forward Network)

    Args:
        dim: 输入通道数
        num_heads: 注意力头数
        window_size: 窗口大小
        mlp_ratio: FFN 隐藏层与输入维度的比例
    """

    def __init__(self, dim, num_heads, window_size=7, mlp_ratio=4.0):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads

        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, window_size, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, dim),
        )

    def forward(self, x):
        """
        Args:
            x: [B, H, W, C]
        """
        B, H, W, C = x.shape

        shortcut = x
        x = self.norm1(x)

        # 填充到窗口大小的整数倍
        pad_r = (self.window_size - W % self.window_size) % self.window_size
        pad_b = (self.window_size - H % self.window_size) % self.window_size
        if pad_r > 0 or pad_b > 0:
            x = F.pad(x, (0, 0, 0, pad_r, 0, pad_b))
        Hp, Wp = x.shape[1], x.shape[2]

        # 窗口分割
        x_windows = window_partition(x, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)

        # 窗口注意力
        attn_windows = self.attn(x_windows)
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)

        # 窗口还原
        x = window_reverse(attn_windows, self.window_size, Hp, Wp)

        # 去除填充
        if pad_r > 0 or pad_b > 0:
            x = x[:, :H, :W, :].contiguous()

        # 残差连接 + FFN
        x = shortcut + x
        x = x + self.mlp(self.norm2(x))
        return x


class SwinTransformerBlock(nn.Module):
    """Swin Transformer 块 (适配 CNN 特征图的输入输出格式)

    接受 [B, C, H, W] 格式的输入，内部转换为 [B, H, W, C] 处理，
    输出同样为 [B, C, H, W] 格式

    Args:
        dim: 通道数
        num_heads: 注意力头数
        depth: Transformer 层数
        window_size: 窗口大小
        mlp_ratio: FFN 扩展比例
    """

    def __init__(self, dim, num_heads=8, depth=2, window_size=7, mlp_ratio=4.0):
        super().__init__()
        self.layers = nn.ModuleList([
            SwinTransformerLayer(dim, num_heads, window_size, mlp_ratio)
            for _ in range(depth)
        ])

    def forward(self, x):
        """
        Args:
            x: [B, C, H, W] (CNN 格式)

        Returns:
            x: [B, C, H, W] (CNN 格式)
        """
        # CNN 格式 -> Transformer 格式
        x = x.permute(0, 2, 3, 1).contiguous()  # [B, H, W, C]

        for layer in self.layers:
            x = layer(x)

        # Transformer 格式 -> CNN 格式
        x = x.permute(0, 3, 1, 2).contiguous()  # [B, C, H, W]
        return x
