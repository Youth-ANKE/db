#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
注意力模块实现文件
当前支持：
- SE
- CBAM
- CA (Coordinate Attention)
- ECA (Efficient Channel Attention)
- SimAM (Simple Parameter-free Attention)
- CA-SA (Coordinate-Spatial Attention, 改进混合注意力模块)

并提供：
- 将注意力模块插入 YOLOv8/YOLO11 等 Ultralytics 模型的函数
- 支持指定插入位置（backbone_last / neck_first / both）
"""

import torch
import torch.nn as nn
import math


# -------------------- 原有 SE 和 CBAM --------------------
class SEBlock(nn.Module):
    """SE（Squeeze-and-Excitation）通道注意力模块"""
    def __init__(self, channel: int, reduction: int = 16):
        super().__init__()
        hidden = max(channel // reduction, 1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channel, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class ChannelAttention(nn.Module):
    """CBAM 的通道注意力子模块"""
    def __init__(self, in_planes: int, ratio: int = 16):
        super().__init__()
        hidden = max(in_planes // ratio, 1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(in_planes, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, in_planes, kernel_size=1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    """CBAM 的空间注意力子模块"""
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        assert kernel_size in (3, 7), "kernel_size 仅支持 3 或 7"
        padding = 3 if kernel_size == 7 else 1
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        cat = torch.cat([avg_out, max_out], dim=1)
        out = self.conv(cat)
        return self.sigmoid(out)


class CBAMBlock(nn.Module):
    """CBAM 注意力模块"""
    def __init__(self, channels: int, ratio: int = 16, kernel_size: int = 7):
        super().__init__()
        self.channel_attention = ChannelAttention(channels, ratio=ratio)
        self.spatial_attention = SpatialAttention(kernel_size=kernel_size)

    def forward(self, x):
        x = x * self.channel_attention(x)
        x = x * self.spatial_attention(x)
        return x


# -------------------- CA --------------------
class CA(nn.Module):
    """Coordinate Attention"""
    def __init__(self, channel, reduction=16):
        super().__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        mid_channels = max(channel // reduction, 1)
        self.conv1 = nn.Conv2d(channel, mid_channels, kernel_size=1)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.act = nn.ReLU()
        self.conv_h = nn.Conv2d(mid_channels, channel, kernel_size=1)
        self.conv_w = nn.Conv2d(mid_channels, channel, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        n, c, h, w = x.shape
        x_h = self.pool_h(x).permute(0, 1, 3, 2)   # [n, c, w, 1]
        x_w = self.pool_w(x)                       # [n, c, h, 1]
        y = torch.cat([x_h, x_w], dim=2)           # [n, c, w+h, 1]
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)
        y_h, y_w = torch.split(y, [w, h], dim=2)
        y_h = self.conv_h(y_h.permute(0, 1, 3, 2)).sigmoid()
        y_w = self.conv_w(y_w).sigmoid()
        return x * y_h * y_w


# -------------------- ECA --------------------
class ECA(nn.Module):
    """Efficient Channel Attention"""
    def __init__(self, channel, gamma=2, b=1):
        super().__init__()
        t = int(abs(math.log(channel, 2) + b) / gamma)
        k = t if t % 2 else t + 1
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=k//2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.avg_pool(x).squeeze(-1).transpose(-1, -2)
        y = self.conv(y).transpose(-1, -2).unsqueeze(-1)
        return x * self.sigmoid(y)


# -------------------- SimAM --------------------
class SimAM(nn.Module):
    """Simple Parameter-free Attention Module"""
    def __init__(self, channel=None, lambda_val=1e-4):
        super().__init__()
        self.lambda_val = lambda_val

    def forward(self, x):
        n, c, h, w = x.shape
        mu = x.mean(dim=[2,3], keepdim=True)
        var = ((x - mu) ** 2).mean(dim=[2,3], keepdim=True)
        e = (x - mu) ** 2 / (4 * (var + self.lambda_val)) + 0.5
        scale = 1 / (1 + e)
        return x * scale



# -------------------- SA：空间局部增强分支（用于 CA-SA 组件消融） --------------------
class SpatialOnlyAttention(nn.Module):
    """轻量空间注意力分支，用于验证 CA-SA 中 SA 分支的独立贡献。"""
    def __init__(self, channel, reduction=16):
        super().__init__()
        mid_channels = max(channel // reduction, 1)
        self.net = nn.Sequential(
            nn.Conv2d(channel, mid_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.net(x)

# -------------------- CA-SA 改进混合注意力模块 --------------------
class CASABlock(nn.Module):
    """
    CA-SA (Coordinate-Spatial Attention) 混合注意力模块
    
    针对头盔小目标检测的改进：
    1. 坐标注意力分支：捕获位置信息，定位小目标在图像中的精确位置
    2. 空间注意力分支：增强局部特征响应，提升小目标的特征表达
    3. 跨分支交互：坐标信息指导空间注意力聚焦，空间特征增强坐标感知
    
    相比单独的 CA 或 CBAM：
    - 比 CA 多了空间注意力的局部增强能力
    - 比 CBAM 多了坐标级别的位置感知能力
    - 参数量适中，不会显著增加计算负担
    """
    def __init__(self, channel, reduction=16):
        super().__init__()
        # ---- 坐标注意力分支 ----
        mid_channels = max(channel // reduction, 1)
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.conv1 = nn.Conv2d(channel, mid_channels, kernel_size=1)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.act = nn.ReLU()
        self.conv_h = nn.Conv2d(mid_channels, channel, kernel_size=1)
        self.conv_w = nn.Conv2d(mid_channels, channel, kernel_size=1)
        
        # ---- 空间注意力分支 ----
        self.spatial_pool = nn.AdaptiveAvgPool2d(1)
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(channel, mid_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, channel, kernel_size=1, bias=False),
        )
        
        # ---- 跨分支融合 ----
        self.fusion = nn.Sequential(
            nn.Conv2d(channel * 2, channel, kernel_size=1, bias=False),
            nn.BatchNorm2d(channel),
            nn.Sigmoid(),
        )
        
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        n, c, h, w = x.shape
        
        # 坐标注意力分支
        x_h = self.pool_h(x).permute(0, 1, 3, 2)   # [n, c, w, 1]
        x_w = self.pool_w(x)                       # [n, c, h, 1]
        y = torch.cat([x_h, x_w], dim=2)           # [n, c, w+h, 1]
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)
        y_h, y_w = torch.split(y, [w, h], dim=2)
        ca_h = self.conv_h(y_h.permute(0, 1, 3, 2)).sigmoid()  # [n, c, 1, w]
        ca_w = self.conv_w(y_w).sigmoid()                      # [n, c, h, 1]
        ca_out = x * ca_h * ca_w
        
        # 空间注意力分支
        sa_weight = self.spatial_conv(self.spatial_pool(x).expand(-1, -1, h, w))
        sa_out = x * self.sigmoid(sa_weight)
        
        # 跨分支融合
        fused = self.fusion(torch.cat([ca_out, sa_out], dim=1))
        
        return x * fused


# -------------------- 通用包装层 --------------------
class LayerWithAttention(nn.Module):
    """将原始层包装为：原始层 -> 注意力模块
    保留原始层的 f/i/type 等属性，确保 YOLO forward 兼容
    """
    def __init__(self, original_layer: nn.Module, attention_layer: nn.Module):
        super().__init__()
        self.original_layer = original_layer
        self.attention_layer = attention_layer
        # 复制 YOLO forward 所需的关键属性
        for attr in ('f', 'i', 'type', '_from'):
            if hasattr(original_layer, attr):
                setattr(self, attr, getattr(original_layer, attr))

    def forward(self, x):
        x = self.original_layer(x)
        x = self.attention_layer(x)
        return x


def infer_out_channels(module: nn.Module):
    """尽量从不同模块结构中推断输出通道数"""
    if hasattr(module, "conv") and hasattr(module.conv, "out_channels"):
        return module.conv.out_channels
    for attr_name in ["cv2", "cv3", "cv1"]:
        if hasattr(module, attr_name):
            sub = getattr(module, attr_name)
            if hasattr(sub, "conv") and hasattr(sub.conv, "out_channels"):
                return sub.conv.out_channels
    if hasattr(module, "convs"):
        try:
            last_conv = module.convs[-1]
            if hasattr(last_conv, "out_channels"):
                return last_conv.out_channels
        except Exception:
            pass
    return None


def find_insertion_indices(layers):
    """
    基于 Ultralytics YOLO 的模块序列自动定位注意力插入点。

    原项目把“最后一个 C2f/Conv”当作 backbone_last，实际可能落在 neck，
    导致 backbone/neck 位置消融不严谨。这里以第一个 Upsample/Concat 作为 neck 起点，
    分别选择 backbone 最后一个可包装层、neck 第一个可包装层。
    """
    candidates = []
    for i, layer in enumerate(layers):
        layer_type = str(type(layer))
        if any(k in layer_type for k in ["C2f", "C3", "C3k2", "Bottleneck", "Conv"]):
            # 避免 Detect/Concat/Upsample 等非特征变换层
            if not any(k in layer_type for k in ["Detect", "Concat", "Upsample"]):
                candidates.append(i)

    neck_start = None
    for i, layer in enumerate(layers):
        layer_type = str(type(layer))
        if "Upsample" in layer_type or "Concat" in layer_type:
            neck_start = i
            break

    if neck_start is None:
        # fallback: YOLOv8/YOLO11 nano 常见 backbone 约占前 10 层
        neck_start = min(10, len(layers) - 1)

    backbone_candidates = [i for i in candidates if i < neck_start]
    neck_candidates = [i for i in candidates if i >= neck_start]

    return {
        "backbone_last": backbone_candidates[-1] if backbone_candidates else (candidates[-1] if candidates else -1),
        "neck_first": neck_candidates[0] if neck_candidates else (candidates[-1] if candidates else -1),
    }


def count_attention_layers(model) -> int:
    """统计已插入的 LayerWithAttention 层数量。"""
    try:
        return sum(1 for m in model.model.model if isinstance(m, LayerWithAttention))
    except Exception:
        return 0

def _create_attention_module(attention_type: str, out_channels: int):
    """根据类型创建注意力模块"""
    if attention_type == "se":
        return SEBlock(out_channels)
    elif attention_type == "cbam":
        return CBAMBlock(out_channels)
    elif attention_type == "ca":
        return CA(out_channels)
    elif attention_type == "eca":
        return ECA(out_channels)
    elif attention_type == "simam":
        return SimAM(out_channels)
    elif attention_type == "sa":
        return SpatialOnlyAttention(out_channels)
    elif attention_type == "casa":
        return CASABlock(out_channels)
    else:
        raise ValueError(f"未知注意力类型: {attention_type}")


def add_attention_to_yolo(model, attention_type: str = "se", position: str = "backbone_last"):
    """
    在 YOLO 模型的指定位置插入注意力模块
    
    参数:
        model: YOLO 模型
        attention_type: 注意力类型 (se/cbam/ca/eca/simam/casa)
        position: 插入位置
            - "backbone_last": backbone 最后一个 C2f/Conv 层后（原方案）
            - "neck_first": neck 第一个 C2f 层后
            - "both": backbone + neck 同时插入
    """
    valid_types = ["se", "cbam", "ca", "sa", "eca", "simam", "casa"]
    if attention_type not in valid_types:
        print(f"⚠️ 未知注意力类型: {attention_type}，跳过插入")
        return model

    try:
        backbone = model.model.model
        indices = find_insertion_indices(backbone)
        
        # 确定要插入的位置列表
        insert_positions = []
        if position == "backbone_last":
            insert_positions = [("backbone_last", indices["backbone_last"])]
        elif position == "neck_first":
            insert_positions = [("neck_first", indices["neck_first"])]
        elif position == "both":
            insert_positions = [
                ("backbone_last", indices["backbone_last"]),
                ("neck_first", indices["neck_first"]),
            ]
        else:
            print(f"⚠️ 未知插入位置: {position}，使用默认 backbone_last")
            insert_positions = [("backbone_last", indices["backbone_last"])]

        for pos_name, insert_idx in insert_positions:
            if insert_idx == -1:
                print(f"⚠️ 未找到适合的插入位置: {pos_name}，跳过")
                continue

            target_layer = backbone[insert_idx]
            out_channels = infer_out_channels(target_layer)
            if out_channels is None:
                out_channels = 256
                print(f"⚠️ 自动推断通道失败，使用默认值 {out_channels}")

            attn = _create_attention_module(attention_type, out_channels)
            wrapped = LayerWithAttention(target_layer, attn)

            # 复制 YOLO forward 所需的关键属性到包装层
            for attr in ('f', 'i', 'type', '_from'):
                if hasattr(target_layer, attr):
                    setattr(wrapped, attr, getattr(target_layer, attr))

            backbone[insert_idx] = wrapped
            print(f"✅ 已在 {pos_name} (第 {insert_idx} 层) 插入 {attention_type.upper()} 注意力模块 "
                  f"(out_channels={out_channels}, params={sum(p.numel() for p in attn.parameters())})")

        # 验证注意力模块已正确插入
        attn_count = sum(1 for m in backbone if isinstance(m, LayerWithAttention))
        print(f"✅ 注意力模块验证: 共 {attn_count} 个 LayerWithAttention 层已插入")

        return model

    except Exception as e:
        import traceback
        print(f"⚠️ 插入注意力模块失败: {e}")
        traceback.print_exc()
        return model



def assert_attention_inserted(model, expected_min: int = 1):
    """训练/导出前的结构检查，防止注意力实验退化为普通 YOLO。"""
    n = count_attention_layers(model)
    if n < expected_min:
        raise RuntimeError(f"注意力模块插入失败：期望至少 {expected_min} 个，实际 {n} 个")
    return n
