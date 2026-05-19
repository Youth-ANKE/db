#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
模型工厂文件
作用：
1. 根据模型名称创建 YOLO 模型
2. 可选插入注意力模块（支持指定位置）
3. 统一管理模型构建逻辑

关键修复：
- 注意力模块会在模型构建后立即插入
- 通过 _attention_config 属性标记已插入注意力的模型
- 训练时将修改后的 nn.Module 直接传给 Trainer，避免模型被重建
"""

from ultralytics import YOLO
from config import BASE_CONFIG
from models.attention import add_attention_to_yolo


def create_model(model_name: str = "yolov8n", attention_type: str = "none", position: str = "backbone_last"):
    """
    创建模型
    参数：
    - model_name: yolov8n / yolo11n / yolov5n
    - attention_type: none / se / cbam / ca / eca / simam / casa
    - position: backbone_last / neck_first / both
    """
    registry = BASE_CONFIG["model_registry"]
    if model_name not in registry:
        raise ValueError(f"未知模型名: {model_name}，可选: {list(registry.keys())}")

    weight = registry[model_name]
    print(f"🚀 创建模型: {model_name} -> {weight}")
    model = YOLO(weight)

    if attention_type and attention_type != "none":
        model = add_attention_to_yolo(model, attention_type=attention_type, position=position)
        # 标记注意力配置，训练时需要传递修改后的模型
        model._attention_type = attention_type
        model._attention_position = position
        print(f"✅ 已标记注意力配置: type={attention_type}, position={position}")
    else:
        model._attention_type = "none"
        model._attention_position = "none"

    return model
