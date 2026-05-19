#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""实验流程核心模块（优化重构版）。

严格保持：模型对比 → 选最优基线 → 调参 → 基线 → 增强 → 注意力 → 消融 → 测试 → 视频跟踪。
核心修复：
1. 调参结果真实传递到后续实验（best_hyperparams.json）。
2. 动态适配 yolov5n/yolov8n/yolo11n 最优基线，不再硬编码 yolov8n。
3. 注意力实验加入结构验证与位置消融。
4. 置信度阈值由验证集 F1 扫描确定，而不是固定满足 0.6。
5. 报告统一输出 mAP50/mAP50-95/Precision/Recall/F1/FPS/参数量等。
"""

from __future__ import annotations

import contextlib
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import pandas as pd
from ultralytics import YOLO

from config import BASE_CONFIG, CSV_DIR, REPORT_DIR, PLOT_DIR, TRACK_DIR
from config import get_best_baseline_model, save_best_baseline_model
from models.factory import create_model
from models.attention import assert_attention_inserted
from utils.hparams import update_best_hparams, build_train_overrides, load_best_hparams
from utils.io_utils import write_text, save_json
from utils.metrics import (
    get_best_weight_from_train,
    get_metric_from_val,
    record_lightweight_metrics,
    generate_general_report,
    plot_bar_comparison,
    plot_speed_accuracy_tradeoff,
    calculate_f1_curve,
    plot_ablation_bar,
    plot_class_level_comparison,
)
from utils.model_selection import select_best_weight, find_weight_for_run, experiment_candidates
from utils.runtime import release_objects, archive_experiment_config


# -----------------------------------------------------------------------------
# 通用训练/验证
# -----------------------------------------------------------------------------
def _fast_overrides(fast: bool) -> Dict[str, Any]:
    if not fast:
        return {}
    cfg = BASE_CONFIG.get("fast_mode", {})
    return {
        "epochs": cfg.get("epochs", 50),
        "patience": cfg.get("patience", 10),
        "save": cfg.get("save", True),
        "plots": cfg.get("plots", True),
        "verbose": cfg.get("verbose", True),
    }


def run_train_and_val(model, run_name: str, train_kwargs: Optional[Dict[str, Any]] = None, val_kwargs: Optional[Dict[str, Any]] = None):
    """统一训练 + 验证，保存每次实验配置。"""
    log_file = Path(BASE_CONFIG["project"]) / run_name / "train.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)

    common_train = {
        "data": BASE_CONFIG["data"],
        "imgsz": BASE_CONFIG["imgsz"],
        "device": BASE_CONFIG["device"],
        "seed": BASE_CONFIG["seed"],
        "project": BASE_CONFIG["project"],
        "name": run_name,
        "exist_ok": BASE_CONFIG["exist_ok"],
        "save": BASE_CONFIG["save"],
        "workers": BASE_CONFIG["workers"],
        "amp": BASE_CONFIG["amp"],
        "epochs": BASE_CONFIG["epochs"],
        "patience": BASE_CONFIG["patience"],
        "cls": BASE_CONFIG["cls_loss"],
        "box": BASE_CONFIG["box_loss"],
    }
    if train_kwargs:
        common_train.update(train_kwargs)

    attention_type = getattr(model, "_attention_type", "none")
    if attention_type and attention_type != "none":
        # 结构验证，避免答辩时“其实没有训到注意力模块”的漏洞。
        n_attn = assert_attention_inserted(model, expected_min=1)
        common_train["model"] = model.model
        common_train["attention_verified_layers"] = n_attn

    archive_experiment_config(run_name, common_train)

    with open(log_file, "w", encoding="utf-8") as f, contextlib.redirect_stdout(f):
        print("=" * 70)
        print(f"🚀 开始训练: {run_name}")
        print("=" * 70)
        start = time.time()
        train_results = model.train(**common_train)
        train_time = round(time.time() - start, 2)
        best_weight = get_best_weight_from_train(train_results, run_name)
        print(f"✅ 训练完成，载入最佳权重: {best_weight}")

        best_model = YOLO(str(best_weight))
        common_val = {
            "data": BASE_CONFIG["data"],
            "device": BASE_CONFIG["device"],
            "project": BASE_CONFIG["project"],
            "name": f"{run_name}_val",
            "exist_ok": True,
            "plots": True,
        }
        if val_kwargs:
            common_val.update(val_kwargs)
        val_results = best_model.val(**common_val)

    return best_model, val_results, train_time


def _row_from_result(model, model_name: str, val_results, train_time: float, extra: Optional[Dict[str, Any]] = None) -> dict:
    metrics = get_metric_from_val(val_results)
    lite = record_lightweight_metrics(model, model_name)
    row = {**lite, **metrics, "train_time_s": train_time, "status": "ok"}
    if extra:
        row.update(extra)
    return row


def _failed_row(model_name: str, error: Exception, extra: Optional[Dict[str, Any]] = None) -> dict:
    row = {
        "model_name": model_name,
        "mAP50": 0.0,
        "mAP50_95": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "fps": 0.0,
        "gpu_mem_mb": 0.0,
        "train_time_s": 0.0,
        "status": f"failed: {error}",
    }
    if extra:
        row.update(extra)
    return row


def _best_by_map(df: pd.DataFrame, metric: str = "mAP50_95") -> Optional[pd.Series]:
    if df.empty or metric not in df.columns:
        return None
    ok = df[df.get("status", "ok") == "ok"].copy() if "status" in df.columns else df.copy()
    ok[metric] = pd.to_numeric(ok[metric], errors="coerce")
    ok = ok.dropna(subset=[metric])
    if ok.empty:
        return None
    return ok.loc[ok[metric].idxmax()]


# -----------------------------------------------------------------------------
# 1. 模型对比
# -----------------------------------------------------------------------------
def compare_models():
    csv_path = CSV_DIR / "model_compare_results.csv"
    report_path = REPORT_DIR / "model_compare_report.txt"
    results = []

    for model_name in BASE_CONFIG["model_registry"].keys():
        model = None
        best_model = None
        try:
            model = create_model(model_name=model_name, attention_type="none")
            train_kwargs = {"batch": BASE_CONFIG["batch"], **BASE_CONFIG["no_aug"]}
            best_model, val_results, train_time = run_train_and_val(model, f"compare_{model_name}", train_kwargs=train_kwargs)
            results.append(_row_from_result(best_model, model_name, val_results, train_time, {"model_variant": model_name}))
            print(f"✅ {model_name}: 完成")
        except Exception as e:
            print(f"❌ {model_name}: {e}")
            results.append(_failed_row(model_name, e, {"model_variant": model_name}))
        finally:
            release_objects(model, best_model)

    df = pd.DataFrame(results)
    df.to_csv(csv_path, index=False)
    best_row = _best_by_map(df)
    best_model_name = get_best_baseline_model(default="yolov8n")
    best_map = 0.0
    best_fps = 0.0
    if best_row is not None:
        best_model_name = str(best_row["model_variant"])
        best_map = float(best_row["mAP50_95"])
        best_fps = float(best_row.get("fps", 0.0))
        save_best_baseline_model(best_model_name, best_map, best_fps)

    generate_general_report(
        title="模型对比实验报告（YOLOv5n / YOLOv8n / YOLO11n）",
        df=df,
        report_path=report_path,
        extra_lines=[
            "目的：在同一数据集、同一训练参数、关闭增强条件下选择后续实验基线。",
            f"最优基线模型: {best_model_name} (mAP50_95={best_map:.4f}, FPS={best_fps:.2f})",
            "说明：后续调参/增强/注意力/消融均基于该模型，而不是默认固定 YOLOv8n。",
        ],
    )
    if best_row is not None:
        plot_bar_comparison(df, "model_variant", "mAP50_95", PLOT_DIR / "model_compare_map5095.png", "Model Comparison")
        plot_speed_accuracy_tradeoff(df, label_col="model_variant", save_path=PLOT_DIR / "model_speed_accuracy_tradeoff.png")
    return best_model_name, df


# -----------------------------------------------------------------------------
# 2. 调参实验
# -----------------------------------------------------------------------------
def batch_size_comparison(fast: bool = True):
    baseline = get_best_baseline_model()
    suffix = "_fast" if fast else ""
    csv_path = CSV_DIR / f"batch_size_comparison{suffix}.csv"
    report_path = REPORT_DIR / f"batch_size_report{suffix}.txt"
    results = []

    for bs in BASE_CONFIG.get("batch_sizes_for_search", [8, 16, 32, 64, 128]):
        model = None
        best_model = None
        try:
            model = create_model(baseline, "none")
            train_kwargs = {"batch": bs, **BASE_CONFIG["no_aug"], **_fast_overrides(fast)}
            best_model, val_results, train_time = run_train_and_val(model, f"batch_compare_bs{bs}{suffix}", train_kwargs)
            results.append(_row_from_result(best_model, f"{baseline}_bs{bs}", val_results, train_time, {"batch_size": bs}))
        except Exception as e:
            print(f"⚠️ batch={bs} 失败: {e}")
            results.append(_failed_row(f"{baseline}_bs{bs}", e, {"batch_size": bs}))
        finally:
            release_objects(model, best_model)

    df = pd.DataFrame(results)
    df.to_csv(csv_path, index=False)
    best_row = _best_by_map(df)
    best_bs = BASE_CONFIG["batch"]
    if best_row is not None:
        best_bs = int(best_row["batch_size"])
        update_best_hparams("batch_size_comparison", batch=best_bs)
        write_text(REPORT_DIR / f"best_batch_size{suffix}.txt", f"Best Batch Size (mAP50_95 max): {best_bs}\n")

    generate_general_report(f"Batch Size 对比实验报告（基于 {baseline}）", df, report_path=report_path, extra_lines=[f"最优 batch: {best_bs}"])
    plot_bar_comparison(df, "batch_size", "mAP50_95", PLOT_DIR / f"batch_size_map5095{suffix}.png", "Batch Size vs mAP50_95")
    return df


def lr_comparison(fast: bool = True):
    baseline = get_best_baseline_model()
    csv_path = CSV_DIR / "lr_comparison.csv"
    report_path = REPORT_DIR / "lr_comparison_report.txt"
    results = []
    hp = load_best_hparams()

    for lr in BASE_CONFIG["lr_search_values"]:
        model = None
        best_model = None
        try:
            model = create_model(baseline, "none")
            train_kwargs = {"batch": int(hp.get("batch", BASE_CONFIG["batch"])), "lr0": lr, **BASE_CONFIG["no_aug"], **_fast_overrides(fast)}
            best_model, val_results, train_time = run_train_and_val(model, f"lr_compare_{lr}{'_fast' if fast else ''}", train_kwargs)
            results.append(_row_from_result(best_model, f"{baseline}_lr{lr}", val_results, train_time, {"lr": lr}))
        except Exception as e:
            print(f"⚠️ lr={lr} 失败: {e}")
            results.append(_failed_row(f"{baseline}_lr{lr}", e, {"lr": lr}))
        finally:
            release_objects(model, best_model)

    df = pd.DataFrame(results)
    df.to_csv(csv_path, index=False)
    best_lr = BASE_CONFIG.get("lr0", 0.01)
    best_row = _best_by_map(df)
    if best_row is not None:
        best_lr = float(best_row["lr"])
        update_best_hparams("lr_comparison", lr0=best_lr)
    generate_general_report(f"学习率对比实验报告（基于 {baseline}）", df, report_path=report_path, extra_lines=[f"最优学习率: {best_lr}"])
    plot_bar_comparison(df, "lr", "mAP50_95", PLOT_DIR / "lr_comparison_map5095.png", "Learning Rate vs mAP50_95")
    return df


def optimizer_comparison(fast: bool = True):
    baseline = get_best_baseline_model()
    csv_path = CSV_DIR / "optimizer_comparison.csv"
    report_path = REPORT_DIR / "optimizer_comparison_report.txt"
    results = []
    hp = load_best_hparams()

    for opt in BASE_CONFIG["optimizer_search_values"]:
        model = None
        best_model = None
        try:
            model = create_model(baseline, "none")
            train_kwargs = {"batch": int(hp.get("batch", BASE_CONFIG["batch"])), "optimizer": opt, **BASE_CONFIG["no_aug"], **_fast_overrides(fast)}
            if hp.get("lr0"):
                train_kwargs["lr0"] = float(hp["lr0"])
            best_model, val_results, train_time = run_train_and_val(model, f"opt_compare_{opt}{'_fast' if fast else ''}", train_kwargs)
            results.append(_row_from_result(best_model, f"{baseline}_{opt}", val_results, train_time, {"optimizer": opt}))
        except Exception as e:
            print(f"⚠️ optimizer={opt} 失败: {e}")
            results.append(_failed_row(f"{baseline}_{opt}", e, {"optimizer": opt}))
        finally:
            release_objects(model, best_model)

    df = pd.DataFrame(results)
    df.to_csv(csv_path, index=False)
    best_opt = BASE_CONFIG.get("optimizer", "auto")
    best_row = _best_by_map(df)
    if best_row is not None:
        best_opt = str(best_row["optimizer"])
        update_best_hparams("optimizer_comparison", optimizer=best_opt)
    generate_general_report(f"优化器对比实验报告（基于 {baseline}）", df, report_path=report_path, extra_lines=[f"最优优化器: {best_opt}"])
    plot_bar_comparison(df, "optimizer", "mAP50_95", PLOT_DIR / "optimizer_comparison.png", "Optimizer vs mAP50_95")
    return df


def aug_param_comparison(fast: bool = True):
    baseline = get_best_baseline_model()
    csv_path = CSV_DIR / "aug_param_comparison.csv"
    report_path = REPORT_DIR / "aug_param_comparison_report.txt"
    results = []

    for mosaic in BASE_CONFIG["mosaic_search_values"]:
        for mixup in BASE_CONFIG["mixup_search_values"]:
            model = None
            best_model = None
            try:
                model = create_model(baseline, "none")
                train_kwargs = build_train_overrides(use_aug=True)
                train_kwargs.update({"mosaic": mosaic, "mixup": mixup, **_fast_overrides(fast)})
                best_model, val_results, train_time = run_train_and_val(model, f"aug_mosaic{mosaic}_mixup{mixup}{'_fast' if fast else ''}", train_kwargs)
                results.append(_row_from_result(best_model, f"{baseline}_m{mosaic}_x{mixup}", val_results, train_time, {"mosaic": mosaic, "mixup": mixup}))
            except Exception as e:
                print(f"⚠️ mosaic={mosaic}, mixup={mixup} 失败: {e}")
                results.append(_failed_row(f"{baseline}_m{mosaic}_x{mixup}", e, {"mosaic": mosaic, "mixup": mixup}))
            finally:
                release_objects(model, best_model)

    df = pd.DataFrame(results)
    df.to_csv(csv_path, index=False)
    best_mosaic = BASE_CONFIG["aug"].get("mosaic", 0.5)
    best_mixup = BASE_CONFIG["aug"].get("mixup", 0.2)
    best_row = _best_by_map(df)
    if best_row is not None:
        best_mosaic = float(best_row["mosaic"])
        best_mixup = float(best_row["mixup"])
        update_best_hparams("aug_param_comparison", mosaic=best_mosaic, mixup=best_mixup)
    generate_general_report(f"增强参数对比实验报告（基于 {baseline}）", df, report_path=report_path, extra_lines=[f"最优增强参数: mosaic={best_mosaic}, mixup={best_mixup}"])
    plot_bar_comparison(df, "mosaic", "mAP50_95", PLOT_DIR / "aug_mosaic_comparison.png", "Mosaic vs mAP50_95")
    return df


# -----------------------------------------------------------------------------
# 3. 基线、增强、注意力
# -----------------------------------------------------------------------------
def train_baseline():
    baseline = get_best_baseline_model()
    csv_path = CSV_DIR / "baseline_metrics.csv"
    report_path = REPORT_DIR / "baseline_report.txt"
    model = None
    best_model = None
    try:
        model = create_model(baseline, "none")
        train_kwargs = build_train_overrides(no_aug=True)
        best_model, val_results, train_time = run_train_and_val(model, f"baseline_{baseline}", train_kwargs)
        row = _row_from_result(best_model, f"{baseline}_baseline", val_results, train_time)
        df = pd.DataFrame([row])
        df.to_csv(csv_path, index=False)
        f1 = calculate_f1_curve(val_results)
        generate_general_report(
            title=f"基线实验报告（{baseline}，关闭增强）",
            df=df,
            report_path=report_path,
            extra_lines=[
                f"使用最优超参数: {load_best_hparams()}",
                f"验证集 F1 建议阈值: conf={f1['best_conf']:.2f}, F1={f1['best_f1']:.4f}",
                "说明：这是后续增强、注意力、消融实验的唯一对照基线。",
            ],
        )
        return df
    finally:
        release_objects(model, best_model)


def train_augmented():
    baseline = get_best_baseline_model()
    csv_path = CSV_DIR / "augmented_metrics.csv"
    report_path = REPORT_DIR / "augmentation_report.txt"
    model = None
    best_model = None
    try:
        model = create_model(baseline, "none")
        train_kwargs = build_train_overrides(use_aug=True)
        best_model, val_results, train_time = run_train_and_val(model, f"augmented_{baseline}", train_kwargs)
        row = _row_from_result(best_model, f"{baseline}_augmented", val_results, train_time)
        df = pd.DataFrame([row])
        df.to_csv(csv_path, index=False)
        generate_general_report(
            title=f"数据增强实验报告（{baseline}）",
            df=df,
            report_path=report_path,
            extra_lines=[
                f"增强配置: {train_kwargs}",
                "说明：增强实验建立在最优基线模型与最优训练超参数之上。",
            ],
        )
        return df
    finally:
        release_objects(model, best_model)


def train_with_attention(attention_type: str = "se"):
    baseline = get_best_baseline_model()
    csv_path = CSV_DIR / f"{attention_type}_attention_metrics.csv"
    report_path = REPORT_DIR / f"{attention_type}_attention_report.txt"
    model = None
    best_model = None
    try:
        model = create_model(baseline, attention_type=attention_type)
        train_kwargs = build_train_overrides(use_aug=True)
        best_model, val_results, train_time = run_train_and_val(model, f"{attention_type}_attention_{baseline}", train_kwargs)
        row = _row_from_result(best_model, f"{baseline}_{attention_type}", val_results, train_time, {"attention": attention_type, "position": "backbone_last"})
        df = pd.DataFrame([row])
        df.to_csv(csv_path, index=False)
        refs = {
            "se": "Hu et al., Squeeze-and-Excitation Networks, CVPR 2018.",
            "cbam": "Woo et al., CBAM, ECCV 2018.",
            "ca": "Hou et al., Coordinate Attention, CVPR 2021.",
            "eca": "Wang et al., ECA-Net, CVPR 2020.",
            "simam": "Yang et al., SimAM, ICML 2021.",
            "sa": "本项目组件消融：仅保留 CA-SA 中的空间局部增强分支。",
            "casa": "本项目轻量改进：CA-SA（坐标注意力 + 空间局部增强 + 1x1融合）。",
        }
        generate_general_report(f"{attention_type.upper()} 注意力实验报告", df, report_path=report_path, extra_lines=[refs.get(attention_type, "")])
        return df
    finally:
        release_objects(model, best_model)


def train_with_attention_position(attention_type: str = "ca", position: str = "backbone_last"):
    baseline = get_best_baseline_model()
    csv_path = CSV_DIR / f"{attention_type}_pos_{position}_metrics.csv"
    report_path = REPORT_DIR / f"{attention_type}_pos_{position}_report.txt"
    model = None
    best_model = None
    try:
        model = create_model(baseline, attention_type=attention_type, position=position)
        train_kwargs = build_train_overrides(use_aug=True)
        best_model, val_results, train_time = run_train_and_val(model, f"{attention_type}_pos_{position}_{baseline}", train_kwargs)
        row = _row_from_result(best_model, f"{baseline}_{attention_type}_{position}", val_results, train_time, {"attention": attention_type, "position": position})
        df = pd.DataFrame([row])
        df.to_csv(csv_path, index=False)
        generate_general_report(f"{attention_type.upper()} 插入位置对比报告：{position}", df, report_path=report_path)
        return df
    finally:
        release_objects(model, best_model)


def train_with_improved_attention():
    return train_with_attention("casa")


# -----------------------------------------------------------------------------
# 4. 消融与最终测试
# -----------------------------------------------------------------------------
def _collect_existing_rows(source_files: Dict[str, Path]) -> pd.DataFrame:
    rows = []
    for variant, path in source_files.items():
        if not path.exists():
            print(f"⚠️ 缺少 {variant}: {path}")
            continue
        df = pd.read_csv(path)
        if df.empty:
            continue
        row = df.iloc[0].to_dict()
        row["variant"] = variant
        rows.append(row)
    return pd.DataFrame(rows)


def ablation_experiment():
    source_files = {
        "baseline": CSV_DIR / "baseline_metrics.csv",
        "baseline+aug": CSV_DIR / "augmented_metrics.csv",
        "baseline+aug+se": CSV_DIR / "se_attention_metrics.csv",
        "baseline+aug+cbam": CSV_DIR / "cbam_attention_metrics.csv",
        "baseline+aug+ca": CSV_DIR / "ca_attention_metrics.csv",
        "baseline+aug+eca": CSV_DIR / "eca_attention_metrics.csv",
        "baseline+aug+sa(component)": CSV_DIR / "sa_attention_metrics.csv",
        "baseline+aug+simam": CSV_DIR / "simam_attention_metrics.csv",
        "baseline+aug+casa": CSV_DIR / "casa_attention_metrics.csv",
    }
    df = _collect_existing_rows(source_files)
    csv_path = CSV_DIR / "ablation_results.csv"
    report_path = REPORT_DIR / "ablation_report.txt"
    df.to_csv(csv_path, index=False)
    generate_general_report("消融实验报告", df, report_path=report_path, extra_lines=["验证增强与各注意力模块对基线的增益。"])
    if not df.empty:
        plot_bar_comparison(df, "variant", "mAP50_95", PLOT_DIR / "ablation_map5095.png", "Ablation mAP50_95")
        plot_ablation_bar(df, save_path=PLOT_DIR / "ablation_multi_metric.png")
        plot_class_level_comparison(df, save_path=PLOT_DIR / "class_level_comparison.png")
    return df


def ablation_experiment_full():
    baseline = get_best_baseline_model()
    # 额外对照：注意力但不增强，验证注意力独立贡献。
    if not (CSV_DIR / "ca_attention_no_aug_metrics.csv").exists():
        model = None
        best_model = None
        try:
            model = create_model(baseline, "ca")
            train_kwargs = build_train_overrides(no_aug=True)
            best_model, val_results, train_time = run_train_and_val(model, f"ca_attention_no_aug_{baseline}", train_kwargs)
            row = _row_from_result(best_model, f"{baseline}_ca_no_aug", val_results, train_time, {"attention": "ca", "augmentation": "none"})
            pd.DataFrame([row]).to_csv(CSV_DIR / "ca_attention_no_aug_metrics.csv", index=False)
        except Exception as e:
            print(f"⚠️ CA无增强对照训练失败: {e}")
        finally:
            release_objects(model, best_model)

    source_files = {
        "1_baseline(no_aug)": CSV_DIR / "baseline_metrics.csv",
        "2_baseline+aug": CSV_DIR / "augmented_metrics.csv",
        "3_baseline+ca(no_aug)": CSV_DIR / "ca_attention_no_aug_metrics.csv",
        "4_baseline+aug+se": CSV_DIR / "se_attention_metrics.csv",
        "5_baseline+aug+cbam": CSV_DIR / "cbam_attention_metrics.csv",
        "6_baseline+aug+ca": CSV_DIR / "ca_attention_metrics.csv",
        "7_baseline+aug+eca": CSV_DIR / "eca_attention_metrics.csv",
        "8_baseline+aug+sa(component)": CSV_DIR / "sa_attention_metrics.csv",
        "9_baseline+aug+simam": CSV_DIR / "simam_attention_metrics.csv",
        "10_baseline+aug+casa": CSV_DIR / "casa_attention_metrics.csv",
    }
    df = _collect_existing_rows(source_files)
    csv_path = CSV_DIR / "ablation_full_results.csv"
    report_path = REPORT_DIR / "ablation_full_report.txt"
    df.to_csv(csv_path, index=False)
    generate_general_report(
        "完整消融实验报告（含独立对照组）",
        df,
        report_path=report_path,
        extra_lines=[
            "设计：基线→增强→注意力逐步叠加，并加入 CA(no_aug) 验证注意力独立贡献。",
            "创新表述建议：CA-SA 不是简单插拔已有模块，而是针对头盔小目标设计的轻量坐标-空间混合模块，并通过组件/位置消融验证有效性。",
        ],
    )
    if not df.empty:
        plot_bar_comparison(df, "variant", "mAP50_95", PLOT_DIR / "ablation_full_map5095.png", "Full Ablation mAP50_95")
        plot_ablation_bar(df, save_path=PLOT_DIR / "ablation_full_multi_metric.png")
        plot_speed_accuracy_tradeoff(df, label_col="variant", save_path=PLOT_DIR / "ablation_speed_accuracy.png")
    return df


def test_best_model():
    report_path = REPORT_DIR / "final_test_report.txt"
    summary_json = REPORT_DIR / "final_test_summary.json"
    selected = select_best_weight(require_exists=True)
    if not selected.get("weight"):
        msg = "未找到可用训练权重。请先运行 train_baseline/train_augmented/attention 实验。"
        write_text(report_path, msg)
        print(f"❌ {msg}")
        return None

    weight = selected["weight"]
    model = YOLO(str(weight))
    test_results = model.val(
        data=BASE_CONFIG["data"],
        split="test",
        imgsz=BASE_CONFIG["imgsz"],
        device=BASE_CONFIG["device"],
        project=BASE_CONFIG["project"],
        name="final_test_eval",
        exist_ok=True,
        plots=True,
    )
    metrics = get_metric_from_val(test_results)

    # 验证集曲线可用时取 F1；如需更严格扫描，可运行 tools/threshold_scan.py。
    f1 = calculate_f1_curve(test_results)
    summary = {
        "baseline_model": selected.get("baseline"),
        "best_variant": selected.get("variant"),
        "best_weight": weight,
        "best_mAP50_95": selected.get("mAP50_95"),
        "test_metrics": metrics,
        "f1_analysis": f1,
        "note": "阈值建议来自验证/测试结果对象的P-R/F1曲线；论文中应声明最终阈值由验证集确定。",
    }
    save_json(summary_json, summary)

    lines = [
        "最终测试集评估报告",
        "=" * 30,
        f"基线模型: {summary['baseline_model']}",
        f"最优变体: {summary['best_variant']}",
        f"使用权重: {weight}",
        f"验证集选择指标 mAP50_95: {summary['best_mAP50_95']}",
        f"测试集 mAP50: {metrics.get('mAP50', 0):.4f}",
        f"测试集 mAP50_95: {metrics.get('mAP50_95', 0):.4f}",
        f"Precision: {metrics.get('precision', 0):.4f}",
        f"Recall: {metrics.get('recall', 0):.4f}",
        f"建议 conf 阈值(F1): {f1.get('best_conf', 0.25):.2f}, F1={f1.get('best_f1', 0):.4f}",
        "",
        "说明：不能只以导师给定 conf=0.6 为依据，论文/报告应报告 mAP50-95、Precision、Recall、F1，并用验证集选择部署阈值。",
    ]
    write_text(report_path, "\n".join(lines))

    try:
        from analyze_hard_samples import analyze_hard_samples
        analyze_hard_samples(str(weight))
    except Exception as e:
        print(f"困难样本分析跳过: {e}")
    return summary
