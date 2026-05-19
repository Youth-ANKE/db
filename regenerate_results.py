#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
从 runs/ 目录的实际训练结果重新生成 experiment_results CSV 文件
修复因汇总逻辑bug导致的CSV数据与实际训练结果不一致的问题
"""

import re
from pathlib import Path
import pandas as pd

from config import BASE_CONFIG, CSV_DIR, REPORT_DIR, get_best_baseline_model
from utils.io_utils import write_text


def find_project_dir():
    """找到包含训练结果的项目目录"""
    candidates = [
        Path("runs/detect/runs/train"),  # 旧版嵌套路径（实际数据在这里）
        Path(BASE_CONFIG["project"]),
        Path("runs/train"),
    ]
    for d in candidates:
        if d.exists() and d.is_dir():
            try:
                subdirs = [p for p in d.iterdir() if p.is_dir()]
                # 检查是否有子目录包含 results.csv
                for subdir in subdirs:
                    if (subdir / "results.csv").exists():
                        return d
            except Exception:
                continue
    return None


def parse_best_metrics_from_csv(results_csv_path):
    """从 results.csv 中提取 best epoch 的指标"""
    if not results_csv_path.exists():
        return None

    try:
        df = pd.read_csv(results_csv_path)
        if df.empty:
            return None

        # 标准化列名：metrics/mAP50-95(B) -> mAP50_95 等
        col_mapping = {}
        for col in df.columns:
            col_lower = col.lower()
            if "mAP50-95" in col or "map50-95" in col_lower:
                col_mapping[col] = "mAP50_95"
            elif ("mAP50" in col or "map50" in col_lower) and "95" not in col:
                col_mapping[col] = "mAP50"
            elif "precision" in col_lower:
                col_mapping[col] = "precision"
            elif "recall" in col_lower and "val" not in col_lower:
                col_mapping[col] = "recall"

        # 找到 mAP50-95 最大的 epoch
        map_col_raw = None
        for col in df.columns:
            if "mAP50-95" in col or "map50-95" in col.lower():
                map_col_raw = col
                break

        if map_col_raw is None:
            best_row = df.iloc[-1]
        else:
            df[map_col_raw] = pd.to_numeric(df[map_col_raw], errors="coerce")
            best_idx = df[map_col_raw].idxmax()
            best_row = df.loc[best_idx]

        metrics = {}
        for raw_col, std_col in col_mapping.items():
            val = best_row[raw_col]
            metrics[std_col] = float(val) if pd.notna(val) else 0.0

        return metrics
    except Exception as e:
        print(f"⚠️ 解析 {results_csv_path} 失败: {e}")
        return None


def parse_train_time_from_csv(results_csv_path):
    """从 results.csv 中获取训练时间"""
    if not results_csv_path.exists():
        return 0.0
    try:
        df = pd.read_csv(results_csv_path)
        if df.empty:
            return 0.0
        time_col = None
        for col in df.columns:
            if "time" in col.lower() and "train" not in col.lower():
                time_col = col
                break
        if time_col:
            total = pd.to_numeric(df[time_col], errors="coerce").sum()
            return round(total, 2)
        return 0.0
    except Exception:
        return 0.0


def read_val_metrics(val_dir):
    """从 val 结果目录读取验证指标"""
    # 尝试从 val 目录的混淆矩阵等文件中提取指标
    # 如果找不到，返回 None
    return None


def regenerate_single_csv(project_dir, run_name, csv_path, extra_cols=None):
    """从训练结果重新生成单个 CSV"""
    train_dir = project_dir / run_name
    results_csv = train_dir / "results.csv"

    if not results_csv.exists():
        print(f"⚠️ 跳过 {run_name}: 未找到 results.csv")
        return False

    metrics = parse_best_metrics_from_csv(results_csv)
    if metrics is None:
        print(f"⚠️ 跳过 {run_name}: 无法解析指标")
        return False

    train_time = parse_train_time_from_csv(results_csv)

    row = {
        "model_name": run_name,
        **metrics,
        "train_time_s": train_time,
        "fps": 0.0,
        "gpu_mem_mb": 0.0,
        "cpu_mem_mb": 0.0,
    }

    if extra_cols:
        row.update(extra_cols)

    df = pd.DataFrame([row])
    df.to_csv(csv_path, index=False)
    print(f"✅ 已重新生成: {csv_path}")
    return True


def regenerate_all():
    """重新生成所有 CSV 文件"""
    baseline = get_best_baseline_model()
    project_dir = find_project_dir()
    if project_dir is None:
        print("❌ 未找到训练结果目录")
        return

    print(f"📁 使用训练结果目录: {project_dir}")

    # 1. 基线实验
    regenerate_single_csv(project_dir, f"baseline_{baseline}",
                          CSV_DIR / "baseline_metrics.csv")

    # 2. 增强实验
    regenerate_single_csv(project_dir, f"augmented_{baseline}",
                          CSV_DIR / "augmented_metrics.csv")

    # 3. 注意力实验
    for attn in ["se", "cbam", "ca", "eca", "simam", "casa"]:
        run_name = f"{attn}_attention_{baseline}"
        regenerate_single_csv(project_dir, run_name,
                              CSV_DIR / f"{attn}_attention_metrics.csv")

    # 4. CA 无增强对照
    regenerate_single_csv(project_dir, f"ca_attention_no_aug_{baseline}",
                          CSV_DIR / "ca_attention_no_aug_metrics.csv")

    # 5. CA 位置对比
    for pos in ["backbone_last", "neck_first", "both"]:
        run_name = f"ca_pos_{pos}_{baseline}"
        regenerate_single_csv(project_dir, run_name,
                              CSV_DIR / f"ca_pos_{pos}_metrics.csv")

    # 6. Batch size 对比
    bs_results = []
    for bs in [8, 16, 32, 64, 128]:
        run_name = f"batch_compare_bs{bs}_fast"
        train_dir = project_dir / run_name
        results_csv = train_dir / "results.csv"
        if results_csv.exists():
            metrics = parse_best_metrics_from_csv(results_csv)
            train_time = parse_train_time_from_csv(results_csv)
            if metrics:
                row = {
                    "model_name": f"{baseline}_bs_{bs}",
                    "batch_size": bs,
                    **metrics,
                    "train_time_s": train_time,
                    "fps": 0.0,
                    "gpu_mem_mb": 0.0,
                    "cpu_mem_mb": 0.0,
                    "status": "ok",
                }
                bs_results.append(row)
        else:
            bs_results.append({
                "model_name": f"{baseline}_bs_{bs}",
                "batch_size": bs,
                "mAP50": 0.0, "mAP50_95": 0.0, "precision": 0.0, "recall": 0.0,
                "fps": 0.0, "gpu_mem_mb": 0.0, "cpu_mem_mb": 0.0,
                "train_time_s": 0.0, "status": "missing",
            })

    if bs_results:
        df = pd.DataFrame(bs_results)
        df.to_csv(CSV_DIR / "batch_size_comparison_fast.csv", index=False)
        print(f"✅ 已重新生成: batch_size_comparison_fast.csv")

    # 7. 学习率对比
    lr_results = []
    for lr in [0.001, 0.005, 0.01, 0.02]:
        run_name = f"lr_compare_{lr}_fast"
        train_dir = project_dir / run_name
        results_csv = train_dir / "results.csv"
        if results_csv.exists():
            metrics = parse_best_metrics_from_csv(results_csv)
            train_time = parse_train_time_from_csv(results_csv)
            if metrics:
                row = {
                    "model_name": f"{baseline}_lr_{lr}",
                    "lr": lr,
                    **metrics,
                    "train_time_s": train_time,
                    "fps": 0.0,
                    "gpu_mem_mb": 0.0,
                    "cpu_mem_mb": 0.0,
                    "status": "ok",
                }
                lr_results.append(row)
        else:
            lr_results.append({
                "model_name": f"{baseline}_lr_{lr}",
                "lr": lr,
                "mAP50": 0.0, "mAP50_95": 0.0, "precision": 0.0, "recall": 0.0,
                "fps": 0.0, "gpu_mem_mb": 0.0, "cpu_mem_mb": 0.0,
                "train_time_s": 0.0, "status": "missing",
            })

    if lr_results:
        df = pd.DataFrame(lr_results)
        df.to_csv(CSV_DIR / "lr_comparison.csv", index=False)
        print(f"✅ 已重新生成: lr_comparison.csv")

    # 8. 增强参数对比
    aug_results = []
    for mosaic in [0.3, 0.5, 0.7]:
        for mixup in [0.1, 0.2, 0.3]:
            run_name = f"aug_mosaic{mosaic}_mixup{mixup}_fast"
            train_dir = project_dir / run_name
            results_csv = train_dir / "results.csv"
            if results_csv.exists():
                metrics = parse_best_metrics_from_csv(results_csv)
                train_time = parse_train_time_from_csv(results_csv)
                if metrics:
                    row = {
                        "model_name": f"yolov8n_m{mosaic}_x{mixup}",
                        "mosaic": mosaic,
                        "mixup": mixup,
                        **metrics,
                        "train_time_s": train_time,
                        "fps": 0.0,
                        "gpu_mem_mb": 0.0,
                        "cpu_mem_mb": 0.0,
                        "status": "ok",
                    }
                    aug_results.append(row)
            else:
                aug_results.append({
                    "model_name": f"yolov8n_m{mosaic}_x{mixup}",
                    "mosaic": mosaic, "mixup": mixup,
                    "mAP50": 0.0, "mAP50_95": 0.0, "precision": 0.0, "recall": 0.0,
                    "fps": 0.0, "gpu_mem_mb": 0.0, "cpu_mem_mb": 0.0,
                    "train_time_s": 0.0, "status": "missing",
                })

    if aug_results:
        df = pd.DataFrame(aug_results)
        df.to_csv(CSV_DIR / "aug_param_comparison.csv", index=False)
        print(f"✅ 已重新生成: aug_param_comparison.csv")

    # 9. 优化器对比
    opt_results = []
    for opt in ["SGD", "Adam", "AdamW"]:
        run_name = f"opt_compare_{opt}_fast"
        train_dir = project_dir / run_name
        results_csv = train_dir / "results.csv"
        if results_csv.exists():
            metrics = parse_best_metrics_from_csv(results_csv)
            train_time = parse_train_time_from_csv(results_csv)
            if metrics:
                row = {
                    "model_name": f"yolov8n_{opt}",
                    "optimizer": opt,
                    **metrics,
                    "train_time_s": train_time,
                    "fps": 0.0,
                    "gpu_mem_mb": 0.0,
                    "cpu_mem_mb": 0.0,
                    "status": "ok",
                }
                opt_results.append(row)
        else:
            opt_results.append({
                "model_name": f"yolov8n_{opt}",
                "optimizer": opt,
                "mAP50": 0.0, "mAP50_95": 0.0, "precision": 0.0, "recall": 0.0,
                "fps": 0.0, "gpu_mem_mb": 0.0, "cpu_mem_mb": 0.0,
                "train_time_s": 0.0, "status": "missing",
            })

    if opt_results:
        df = pd.DataFrame(opt_results)
        df.to_csv(CSV_DIR / "optimizer_comparison.csv", index=False)
        print(f"✅ 已重新生成: optimizer_comparison.csv")

    # 10. 模型对比
    model_results = []
    for model_name in ["yolov5n", "yolov8n", "yolo11n"]:
        for aug_type in ["no_aug", "aug"]:
            run_name = f"compare_{model_name}_{aug_type}"
            train_dir = project_dir / run_name
            results_csv = train_dir / "results.csv"
            if results_csv.exists():
                metrics = parse_best_metrics_from_csv(results_csv)
                train_time = parse_train_time_from_csv(results_csv)
                if metrics:
                    row = {
                        "model_name": model_name,
                        "model_variant": model_name,
                        "aug_type": aug_type,
                        **metrics,
                        "train_time_s": train_time,
                        "fps": 0.0,
                        "gpu_mem_mb": 0.0,
                        "cpu_mem_mb": 0.0,
                        "status": "ok",
                    }
                    model_results.append(row)
            else:
                model_results.append({
                    "model_name": model_name,
                    "model_variant": model_name,
                    "aug_type": aug_type,
                    "mAP50": 0.0, "mAP50_95": 0.0, "precision": 0.0, "recall": 0.0,
                    "fps": 0.0, "gpu_mem_mb": 0.0, "cpu_mem_mb": 0.0,
                    "train_time_s": 0.0, "status": "missing",
                })

    if model_results:
        df = pd.DataFrame(model_results)
        df.to_csv(CSV_DIR / "model_compare_results.csv", index=False)
        print(f"✅ 已重新生成: model_compare_results.csv")

    # 11. 完整消融实验
    ablation_source = {
        "1_baseline": CSV_DIR / "baseline_metrics.csv",
        "2_baseline+aug": CSV_DIR / "augmented_metrics.csv",
        "3_baseline+ca(no_aug)": CSV_DIR / "ca_attention_no_aug_metrics.csv",
        "4_baseline+aug+se": CSV_DIR / "se_attention_metrics.csv",
        "5_baseline+aug+cbam": CSV_DIR / "cbam_attention_metrics.csv",
        "6_baseline+aug+ca": CSV_DIR / "ca_attention_metrics.csv",
        "7_baseline+aug+eca": CSV_DIR / "eca_attention_metrics.csv",
        "8_baseline+aug+simam": CSV_DIR / "simam_attention_metrics.csv",
        "9_baseline+aug+casa": CSV_DIR / "casa_attention_metrics.csv",
    }

    rows = []
    for variant, path in ablation_source.items():
        if path.exists():
            df = pd.read_csv(path)
            if not df.empty:
                row = df.iloc[0].to_dict()
                row["variant"] = variant
                rows.append(row)

    if rows:
        result_df = pd.DataFrame(rows)
        result_df.to_csv(CSV_DIR / "ablation_full_results.csv", index=False)
        print(f"✅ 已重新生成: ablation_full_results.csv")

    print("\n🎉 所有 CSV 文件重新生成完成!")
    print("⚠️ 注意: fps/gpu_mem 等轻量化指标需要重新训练才能更新，当前为占位值 0.0")


if __name__ == "__main__":
    regenerate_all()
