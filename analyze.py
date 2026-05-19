#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
实验结果汇总脚本（优化版）
新增：学习率、优化器、增强参数、CA-SA、注意力位置等实验结果汇总
"""

from pathlib import Path
import pandas as pd

from config import CSV_DIR, REPORT_DIR
from utils.io_utils import write_text


def summarize_csv(csv_path: Path, title: str) -> str:
    if not csv_path.exists():
        return f"[{title}] 未找到文件: {csv_path.name}\n"

    df = pd.read_csv(csv_path)
    if df.empty:
        return f"[{title}] 文件存在但为空: {csv_path.name}\n"

    lines = [title, "-" * len(title)]
    lines.append(f"文件名: {csv_path.name}")
    lines.append(f"记录数: {len(df)}")

    for metric in ["mAP50", "mAP50_95", "precision", "recall", "fps"]:
        if metric in df.columns:
            try:
                best = pd.to_numeric(df[metric], errors="coerce").max()
                lines.append(f"最佳 {metric}: {best:.4f}")
            except Exception:
                pass

    lines.append("")
    return "\n".join(lines)


def main():
    sections = []
    files = [
        # 基础实验
        (CSV_DIR / "baseline_metrics.csv", "基线实验"),
        (CSV_DIR / "batch_size_comparison.csv", "Batch Size 对比实验（完整）"),
        (CSV_DIR / "batch_size_comparison_fast.csv", "Batch Size 对比实验（快速模式）"),
        (CSV_DIR / "augmented_metrics.csv", "增强实验"),
        
        # 注意力实验
        (CSV_DIR / "se_attention_metrics.csv", "SE 注意力实验"),
        (CSV_DIR / "cbam_attention_metrics.csv", "CBAM 注意力实验"),
        (CSV_DIR / "ca_attention_metrics.csv", "CA 注意力实验"),
        (CSV_DIR / "eca_attention_metrics.csv", "ECA 注意力实验"),
        (CSV_DIR / "simam_attention_metrics.csv", "SimAM 注意力实验"),
        (CSV_DIR / "casa_attention_metrics.csv", "CA-SA 改进注意力实验"),
        
        # 注意力位置对比
        (CSV_DIR / "ca_pos_backbone_last_metrics.csv", "CA 注意力位置对比（backbone_last）"),
        (CSV_DIR / "ca_pos_neck_first_metrics.csv", "CA 注意力位置对比（neck_first）"),
        (CSV_DIR / "ca_pos_both_metrics.csv", "CA 注意力位置对比（both）"),
        
        # 超参数搜索
        (CSV_DIR / "lr_comparison.csv", "学习率对比实验"),
        (CSV_DIR / "aug_param_comparison.csv", "增强参数对比实验"),
        (CSV_DIR / "optimizer_comparison.csv", "优化器对比实验"),
        (CSV_DIR / "hyperparam_search_lr_mosaic.csv", "超参数搜索（LR+Mosaic）"),
        (CSV_DIR / "comprehensive_hyperparam_search.csv", "综合超参数搜索"),
        
        # 消融实验
        (CSV_DIR / "ablation_results.csv", "消融实验"),
        (CSV_DIR / "ablation_full_results.csv", "完整消融实验"),
        
        # 模型对比
        (CSV_DIR / "model_compare_results.csv", "扩展模型对比实验"),
    ]

    for path, title in files:
        sections.append(summarize_csv(path, title))

    report = "\n".join(sections)
    out_path = REPORT_DIR / "summary_analysis_report.txt"
    write_text(out_path, report)

    print(report)
    print(f"✅ 汇总分析报告已保存: {out_path}")


if __name__ == "__main__":
    main()
