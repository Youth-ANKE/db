#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""导出模型为 ONNX 和 TensorRT，并测试速度"""

import argparse
import time
from pathlib import Path
import pandas as pd
import numpy as np
from ultralytics import YOLO
from config import BASE_CONFIG, CSV_DIR


def find_best_weight():
    """自动选择验证集 mAP50_95 最高的已训练权重。"""
    from utils.model_selection import select_best_weight
    selected = select_best_weight(require_exists=True, include_position=True)
    weight = selected.get("weight")
    return Path(weight) if weight else None

def export_onnx(weights_path, imgsz=640, half=False):
    model = YOLO(weights_path)
    onnx_path = Path(weights_path).parent / "model.onnx"
    model.export(format="onnx", imgsz=imgsz, half=half, simplify=True)
    print(f"ONNX 导出完成: {onnx_path}")
    return onnx_path


def export_tensorrt(weights_path, imgsz=640, half=True):
    model = YOLO(weights_path)
    engine_path = Path(weights_path).parent / "model.engine"
    model.export(format="engine", imgsz=imgsz, half=half)
    print(f"TensorRT engine 导出完成: {engine_path}")
    return engine_path


def benchmark(model_path, imgsz=640, repeat=100):
    """测试推理速度"""
    model = YOLO(model_path)
    for _ in range(10):
        model(np.random.rand(1, 3, imgsz, imgsz), verbose=False)
    start = time.time()
    for _ in range(repeat):
        model(np.random.rand(1, 3, imgsz, imgsz), verbose=False)
    elapsed = time.time() - start
    fps = repeat / elapsed
    print(f"模型: {model_path}, 平均 FPS: {fps:.2f}")
    return fps


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, help="指定模型权重路径，若不指定则自动选择最优")
    parser.add_argument("--onnx", action="store_true", help="导出 ONNX")
    parser.add_argument("--engine", action="store_true", help="导出 TensorRT engine")
    parser.add_argument("--benchmark", action="store_true", help="运行速度测试")
    args = parser.parse_args()

    if args.weights:
        weights_path = args.weights
    else:
        weights_path = find_best_weight()
        if weights_path is None:
            raise FileNotFoundError("未找到任何模型权重，请先运行训练实验或指定 --weights")
        print(f"自动选择最佳模型: {weights_path}")

    if args.onnx:
        export_onnx(weights_path)
    if args.engine:
        export_tensorrt(weights_path)
    if args.benchmark:
        benchmark(weights_path)

    if not (args.onnx or args.engine or args.benchmark):
        export_onnx(weights_path)
        benchmark(weights_path)
