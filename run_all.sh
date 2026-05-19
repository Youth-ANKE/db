#!/bin/bash
set -e

echo "=========================================="
echo "开始执行完整实验流程（最终版）"
echo "实验流程：模型对比→选最优基线→调参→增强→注意力→消融→测试→跟踪"
echo "=========================================="

# ========== 第1步：模型对比，选择最优基线（必须在最前面）==========
echo "[0/10] 数据集审计"
python main.py --run dataset_audit || true

echo "[1/10] 模型对比实验 (YOLOv5n/YOLOv8n/YOLO11n) → 选最优基线"
python main.py --run compare_models

# ========== 第2步：超参数搜索（快速模式，基于最优基线模型）==========
echo "[2/10] 超参数搜索（快速模式）"
python main.py --run batch_size_comparison --fast
python main.py --run lr_comparison --fast
python main.py --run optimizer_comparison --fast
python main.py --run aug_param_comparison --fast
echo "最优超参数已保存到 experiment_results/reports/best_hyperparams.json"

# ========== 第3步：基线实验 ==========
echo "[3/10] 基线实验（关闭增强）"
python main.py --run train_baseline

# ========== 第4步：数据增强实验 ==========
echo "[4/10] 数据增强实验"
python main.py --run train_augmented

# ========== 第5步：注意力机制对比实验 ==========
echo "[5/10] 注意力机制对比实验（6种）"
python main.py --run train_with_attention --attention se
python main.py --run train_with_attention --attention cbam
python main.py --run train_with_attention --attention ca
python main.py --run train_with_attention --attention eca
python main.py --run train_with_attention --attention sa
python main.py --run train_with_attention --attention simam
python main.py --run train_with_improved_attention

# ========== 第6步：注意力插入位置对比 ==========
echo "[6/10] 注意力插入位置对比实验"
python main.py --run train_with_attention_position --attention ca --position backbone_last
python main.py --run train_with_attention_position --attention ca --position neck_first
python main.py --run train_with_attention_position --attention ca --position both

# ========== 第7步：完整消融实验 ==========
echo "[7/10] 完整消融实验"
python main.py --run ablation_experiment_full

# ========== 第8步：最优模型测试集评估 ==========
echo "[8/10] 最优模型测试集评估"
python main.py --run test_best_model

# ========== 第9步：视频跟踪实验 ==========
echo "[9/10] 视频跟踪实验（含MOTA/MOTP指标）"
python main.py --run video_tracking

# ========== 第10步：汇总分析 ==========
echo "[10/10] 汇总分析"
python analyze.py

# 导出最优模型
echo "导出最优模型 ..."
python export_model.py

echo "=========================================="
echo "🎉 所有实验及分析执行完毕！"
echo "=========================================="
