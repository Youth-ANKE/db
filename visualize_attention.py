#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
注意力机制可视化脚本
功能：
- 生成 Grad-CAM 类似热力图
- 分析不同注意力模块关注的区域
- 对比不同注意力机制的热力图
"""

import argparse
from pathlib import Path
import numpy as np
import cv2
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from config import BASE_CONFIG
from models.factory import create_model


def generate_attention_heatmap(model, image, target_layer_idx=-2):
    """
    生成注意力热力图（基于梯度加权类激活映射的思想）
    
    参数:
        model: YOLO 模型
        image: 输入图片 (BGR, numpy)
        target_layer_idx: 目标层索引
    
    返回:
        heatmap: 热力图 (numpy, 0-255)
    """
    model.model.eval()
    device = next(model.model.parameters()).device
    
    # 预处理图片
    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (BASE_CONFIG["imgsz"], BASE_CONFIG["imgsz"]))
    img_tensor = torch.from_numpy(img_resized).permute(2, 0, 1).float() / 255.0
    img_tensor = img_tensor.unsqueeze(0).to(device)
    
    # 前向传播 + 获取特征图
    features = []
    hooks = []
    
    def hook_fn(module, input, output):
        features.append(output.detach())
    
    # 注册 hook
    backbone = model.model.model
    if abs(target_layer_idx) < len(backbone):
        h = backbone[target_layer_idx].register_forward_hook(hook_fn)
        hooks.append(h)
    
    # 前向传播
    with torch.no_grad():
        try:
            _ = model.model(img_tensor)
        except Exception:
            pass
    
    # 移除 hook
    for h in hooks:
        h.remove()
    
    if not features:
        return np.zeros((BASE_CONFIG["imgsz"], BASE_CONFIG["imgsz"]), dtype=np.uint8)
    
    # 获取特征图
    feat = features[0]
    if isinstance(feat, (list, tuple)):
        feat = feat[0]
    
    # 计算通道注意力权重（均值）
    heatmap = feat.mean(dim=1, keepdim=True).squeeze().cpu().numpy()
    
    # 归一化并缩放到原图大小
    heatmap = np.maximum(heatmap, 0)
    if heatmap.max() > 0:
        heatmap = heatmap / heatmap.max()
    
    heatmap = cv2.resize(heatmap, (BASE_CONFIG["imgsz"], BASE_CONFIG["imgsz"]))
    heatmap = np.uint8(255 * heatmap)
    
    return heatmap


def overlay_heatmap(image, heatmap, alpha=0.4):
    """
    将热力图叠加到原图上
    """
    heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(image, 1 - alpha, heatmap_color, alpha, 0)
    return overlay


def visualize_attention_comparison(image_path, attention_types=None, save_dir=None):
    """
    对比不同注意力机制的热力图
    """
    if attention_types is None:
        attention_types = ["none", "se", "cbam", "ca", "eca", "simam", "casa"]
    
    if save_dir is None:
        from config import PLOT_DIR
        save_dir = PLOT_DIR / "attention_visualization"
    
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # 读取图片
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"⚠️ 无法读取图片: {image_path}")
        return
    
    img_resized = cv2.resize(image, (BASE_CONFIG["imgsz"], BASE_CONFIG["imgsz"]))
    
    n_attention = len(attention_types)
    cols = min(4, n_attention)
    rows = (n_attention + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 5 * rows))
    if rows == 1 and cols == 1:
        axes = np.array([[axes]])
    elif rows == 1:
        axes = axes.reshape(1, -1)
    
    for idx, attn_type in enumerate(attention_types):
        row, col = idx // cols, idx % cols
        ax = axes[row, col]
        
        try:
            model = create_model(model_name="yolov8n", attention_type=attn_type)
            heatmap = generate_attention_heatmap(model, img_resized)
            overlay = overlay_heatmap(img_resized, heatmap)
            
            ax.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
            title = "Baseline (No Attention)" if attn_type == "none" else f"{attn_type.upper()} Attention"
            ax.set_title(title, fontsize=12)
            
            # 清理显存
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as e:
            ax.text(0.5, 0.5, f"Failed: {e}", ha='center', va='center', transform=ax.transAxes)
            ax.set_title(f"{attn_type.upper()} (Failed)", fontsize=12)
        
        ax.axis('off')
    
    # 隐藏空白子图
    for idx in range(n_attention, rows * cols):
        row, col = idx // cols, idx % cols
        axes[row, col].axis('off')
    
    plt.suptitle("Attention Mechanism Visualization Comparison", fontsize=14)
    plt.tight_layout()
    
    save_path = save_dir / "attention_comparison.png"
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"✅ 注意力对比热力图已保存: {save_path}")
    
    return save_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="注意力机制可视化")
    parser.add_argument("--image", type=str, required=True, help="输入图片路径")
    parser.add_argument("--save_dir", type=str, default=None, help="保存目录")
    parser.add_argument("--attention_types", nargs="+", default=None,
                        help="要对比的注意力类型，如 se cbam ca eca simam casa")
    args = parser.parse_args()
    
    visualize_attention_comparison(
        image_path=args.image,
        attention_types=args.attention_types,
        save_dir=args.save_dir,
    )
