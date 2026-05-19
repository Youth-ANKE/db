#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
主入口文件（最终版）
严格按照导师要求的实验流程执行：

1. 模型对比(YOLOv5n/YOLOv8n/YOLO11n) → 选最优基线
2. 最优参数调优(batch size/学习率/优化器)
3. 基线实验
4. 基于最优参数的数据增强实验
5. 基于增强模型的注意力机制对比(SE/CBAM/CA/ECA/SimAM/CA-SA)
6. 注意力插入位置对比
7. 完整消融实验(验证每个改进的单独贡献)
8. 最优模型测试集评估(含F1-score最优置信度)
9. 视频跟踪实验(含MOTA/MOTP指标)
10. UI界面集成最优权重

环环相扣，每步实验依赖前一步的结果。
"""

import argparse

from config import BASE_CONFIG, get_best_baseline_model
from utils.runtime import set_seed, check_gpu_environment
from experiments import (
    compare_models,
    batch_size_comparison,
    lr_comparison,
    optimizer_comparison,
    aug_param_comparison,
    train_baseline,
    train_augmented,
    train_with_attention,
    train_with_attention_position,
    train_with_improved_attention,
    ablation_experiment,
    ablation_experiment_full,
    test_best_model,
)


def parse_args():
    parser = argparse.ArgumentParser(description="基于YOLO的非机动车头盔检测实验平台（最终版）")
    parser.add_argument(
        "--run",
        type=str,
        default="all",
        choices=[
            "all",
            "compare_models",
            "batch_size_comparison",
            "lr_comparison",
            "optimizer_comparison",
            "aug_param_comparison",
            "train_baseline",
            "train_augmented",
            "train_with_attention",
            "ablation_experiment",
            "ablation_experiment_full",
            "train_with_attention_position",
            "train_with_improved_attention",
            "test_best_model",
            "video_tracking",
            "hyperparam_search",
            "dataset_audit",
        ],
        help="指定要运行的实验模块",
    )
    parser.add_argument(
        "--attention",
        type=str,
        default="se",
        choices=["se", "cbam", "ca", "sa", "eca", "simam", "casa"],
        help="仅在 train_with_attention 模式下生效",
    )
    parser.add_argument(
        "--position",
        type=str,
        default="backbone_last",
        choices=["backbone_last", "neck_first", "both"],
        help="注意力插入位置",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="启用快速模式（仅用于筛选实验）",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 70)
    print("基于YOLO的非机动车头盔检测实验平台（最终版）")
    print("实验流程：模型对比→选最优基线→调参→增强→注意力→消融→测试→跟踪")
    print("=" * 70)

    set_seed(BASE_CONFIG["seed"])
    check_gpu_environment()

    if args.run == "compare_models":
        compare_models()

    elif args.run == "batch_size_comparison":
        batch_size_comparison(fast=args.fast)

    elif args.run == "lr_comparison":
        lr_comparison(fast=args.fast)

    elif args.run == "optimizer_comparison":
        optimizer_comparison(fast=args.fast)

    elif args.run == "aug_param_comparison":
        aug_param_comparison(fast=args.fast)

    elif args.run == "train_baseline":
        train_baseline()

    elif args.run == "train_augmented":
        train_augmented()

    elif args.run == "train_with_attention":
        train_with_attention(attention_type=args.attention)

    elif args.run == "ablation_experiment":
        ablation_experiment()

    elif args.run == "ablation_experiment_full":
        ablation_experiment_full()

    elif args.run == "train_with_attention_position":
        train_with_attention_position(attention_type=args.attention, position=args.position)

    elif args.run == "train_with_improved_attention":
        train_with_improved_attention()

    elif args.run == "test_best_model":
        test_best_model()

    elif args.run == "video_tracking":
        from track_video import run_video_tracking_experiment
        run_video_tracking_experiment()

    elif args.run == "hyperparam_search":
        print("🚀 开始综合超参数搜索...")
        batch_size_comparison(fast=True)
        lr_comparison(fast=True)
        optimizer_comparison(fast=True)
        aug_param_comparison(fast=True)
        print("✅ 综合超参数搜索完成，结果已写入 experiment_results/reports/best_hyperparams.json")

    elif args.run == "dataset_audit":
        from tools.dataset_audit import audit_dataset
        audit_dataset()

    elif args.run == "all":
        print("📋 开始执行完整实验流程（环环相扣）")
        print("=" * 70)

        # ========== 第1步：模型对比，选择最优基线（必须在最前面）==========
        print("\n[0/10] 数据集审计（类别分布、空标签、越界标签）")
        try:
            from tools.dataset_audit import audit_dataset
            audit_dataset()
        except Exception as e:
            print(f"⚠️ 数据集审计跳过: {e}")

        print("\n[1/10] 模型对比实验 (YOLOv5n/YOLOv8n/YOLO11n) → 选最优基线")
        best_model_name, _ = compare_models()
        print(f"✅ 最优基线模型: {best_model_name}")

        # ========== 第2步：超参数搜索（基于最优基线模型）==========
        print("\n[2/10] 超参数搜索实验（基于最优基线模型）")
        batch_size_comparison(fast=True)
        lr_comparison(fast=True)
        optimizer_comparison(fast=True)
        aug_param_comparison(fast=True)

        # ========== 第3步：基线实验（使用最优基线+最优参数）==========
        print("\n[3/10] 基线实验（关闭增强）")
        train_baseline()

        # ========== 第4步：数据增强实验 ==========
        print("\n[4/10] 数据增强实验")
        train_augmented()

        # ========== 第5步：注意力机制对比实验 ==========
        print("\n[5/10] 注意力机制对比实验（6种：SE/CBAM/CA/ECA/SimAM/CA-SA）")
        for attn in ["se", "cbam", "ca", "sa", "eca", "simam", "casa"]:
            train_with_attention(attention_type=attn)

        # ========== 第6步：注意力插入位置对比 ==========
        print("\n[6/10] 注意力插入位置对比实验")
        for pos in ["backbone_last", "neck_first", "both"]:
            train_with_attention_position(attention_type="ca", position=pos)

        # ========== 第7步：完整消融实验 ==========
        print("\n[7/10] 完整消融实验")
        ablation_experiment_full()

        # ========== 第8步：最优模型测试集评估 ==========
        print("\n[8/10] 最优模型测试集评估")
        test_summary = test_best_model()

        # ========== 第9步：视频跟踪实验 ==========
        print("\n[9/10] 视频跟踪实验（含MOTA/MOTP指标）")
        try:
            from track_video import run_video_tracking_experiment
            if test_summary and "best_weight" in test_summary:
                run_video_tracking_experiment(weights_path=test_summary["best_weight"])
            else:
                run_video_tracking_experiment()
        except Exception as e:
            print(f"⚠️ 视频跟踪实验跳过: {e}")

        # ========== 第10步：汇总分析 ==========
        print("\n[10/10] 汇总分析")
        try:
            from analyze import main as analyze_main
            analyze_main()
        except Exception as e:
            print(f"⚠️ 汇总分析跳过: {e}")

        print("\n" + "=" * 70)
        print("🎉 所有实验及分析执行完毕！")
        print("📁 实验结果保存在 experiment_results/ 目录下")
        print("📄 最终测试报告: experiment_results/reports/final_test_report.txt")
        print("🎥 视频跟踪报告: experiment_results/tracking/")
        print("=" * 70)

    print("\n✅ 实验执行完成")


if __name__ == "__main__":
    main()
