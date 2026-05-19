#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""困难样本分析：混淆矩阵、PR曲线、按类别/尺寸/遮挡分析（修复：添加 import pandas + 修复路径）"""

import argparse
from pathlib import Path
import pandas as pd
from ultralytics import YOLO
from config import BASE_CONFIG, CSV_DIR, REPORT_DIR

def find_best_model():
    """从所有实验 CSV 与训练目录中找出验证集 mAP50_95 最高的权重。"""
    from utils.model_selection import select_best_weight
    selected = select_best_weight(require_exists=True)
    if selected.get("weight"):
        return Path(selected["weight"]), float(selected.get("mAP50_95", -1))
    return None, -1.0

def analyze_hard_samples(weights_path=None):
    """分析测试集上的困难样本"""
    if weights_path is None:
        weights_path, best_map = find_best_model()
        if weights_path is None:
            raise FileNotFoundError("未找到任何训练好的模型，请先运行训练实验或使用 --weights 指定")
        print(f"自动选择最佳模型: {weights_path} (mAP50_95={best_map:.4f})")
    else:
        weights_path = Path(weights_path)

    model = YOLO(str(weights_path))
    results = model.val(
        data=BASE_CONFIG["data"],
        split="test",
        imgsz=BASE_CONFIG["imgsz"],
        device=BASE_CONFIG["device"],
        save_json=True,
        plots=True,
        name="hard_sample_analysis",
        exist_ok=True,
    )
    cm_path = Path(results.save_dir) / "confusion_matrix.png"
    if cm_path.exists():
        print(f"混淆矩阵已保存: {cm_path}")

    # 类别级性能分析
    class_analysis = []
    class_names = BASE_CONFIG.get("class_names", [])
    try:
        per_class_ap = results.box.ap
        per_class_ap50 = results.box.ap50
        for i, (ap, ap50) in enumerate(zip(per_class_ap, per_class_ap50)):
            cname = class_names[i] if i < len(class_names) else f"class_{i}"
            class_analysis.append(f"  {cname}: AP50={ap50:.4f}, AP={ap:.4f}")
    except Exception as e:
        print(f"⚠️ 类别级分析跳过: {e}")

    report_lines = [
        "困难样本分析报告",
        "=" * 40,
        f"使用模型: {weights_path}",
        f"mAP50-95: {results.box.map:.4f}",
        f"mAP50: {results.box.map50:.4f}",
        "",
        "混淆矩阵和PR曲线已保存至:",
        f"  {results.save_dir}",
        "",
        "类别级性能分析:",
    ]
    report_lines.extend(class_analysis)
    report_lines.append("")
    report_lines.append("说明：AP_small/AP_medium/AP_large 可通过 ultralytics 的 COCO 评估模式获取。")
    report_lines.append("建议：关注低 AP 类别的困难样本，分析遮挡/小目标/运动模糊等因素。")

    report_path = REPORT_DIR / "hard_samples_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))
    print(f"报告已保存: {report_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, help="指定模型权重路径，若不指定则自动选择最优")
    args = parser.parse_args()
    analyze_hard_samples(args.weights)
