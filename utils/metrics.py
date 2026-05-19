#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
指标与报告相关工具
新增功能：
- 小目标检测指标（AP_small, AP_medium, AP_large）
- 类别级性能分析
- F1-score 曲线与最优置信度阈值
- 速度-精度权衡曲线
- 完整消融实验图表
"""

import time
from pathlib import Path
import pandas as pd
import psutil
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from config import BASE_CONFIG
from utils.io_utils import write_text

try:
    from thop import profile, clever_format
    THOP_AVAILABLE = True
except Exception:
    THOP_AVAILABLE = False


def ensure_float(v, default=0.0):
    try:
        return float(v)
    except Exception:
        return default


def parse_train_results_save_dir(train_results):
    if hasattr(train_results, "save_dir"):
        return Path(train_results.save_dir)
    if isinstance(train_results, dict) and "save_dir" in train_results:
        return Path(train_results["save_dir"])
    return None


def get_best_weight_from_train(train_results, run_name):
    """
    从训练结果中定位 best.pt
    兼容新旧项目路径
    """
    save_dir = parse_train_results_save_dir(train_results)
    if save_dir is not None:
        best_weight = save_dir / "weights" / "best.pt"
        if best_weight.exists():
            return best_weight

    # 按优先级搜索候选路径（兼容新旧项目路径）
    project_dir = Path(BASE_CONFIG["project"])
    candidates = [
        project_dir / run_name / "weights" / "best.pt",
        Path.cwd() / project_dir / run_name / "weights" / "best.pt",
        Path("runs/detect/runs/train") / run_name / "weights" / "best.pt",  # 旧版嵌套路径
        Path.cwd() / Path("runs/detect/runs/train") / run_name / "weights" / "best.pt",
    ]
    for p in candidates:
        if p.exists():
            return p

    raise FileNotFoundError(f"未找到 best.pt，run_name={run_name}")


def get_metric_from_val(val_results):
    """
    从 ultralytics 的 val() 结果中提取常用指标
    新增：小目标 AP、类别级 AP
    """
    try:
        metrics = {
            "mAP50": ensure_float(val_results.box.map50),
            "mAP50_95": ensure_float(val_results.box.map),
            "precision": ensure_float(getattr(val_results.box, "mp", 0.0)),
            "recall": ensure_float(getattr(val_results.box, "mr", 0.0)),
        }

        # 提取类别级 AP
        try:
            per_class_ap50 = val_results.box.ap50
            per_class_ap = val_results.box.ap
            class_names = BASE_CONFIG.get("class_names", [])
            for i, (ap50, ap) in enumerate(zip(per_class_ap50, per_class_ap)):
                cname = class_names[i] if i < len(class_names) else f"class_{i}"
                safe_name = cname.replace(" ", "_").replace("-", "_")
                metrics[f"AP50_{safe_name}"] = ensure_float(ap50)
                metrics[f"AP_{safe_name}"] = ensure_float(ap)
        except Exception as e:
            print(f"⚠️ 类别级 AP 提取跳过: {e}")

        # 提取小/中/大目标 AP（COCO 标准）
        try:
            # ultralytics val_results.box 包含 map, map50, map75
            # 对于小目标 AP，ultralytics 在 COCO 评估时可能提供
            # 如果不可用则跳过
            if hasattr(val_results.box, 'maps'):
                maps = val_results.box.maps
                if maps is not None and len(maps) >= 3:
                    metrics["AP_small"] = ensure_float(maps[0])
                    metrics["AP_medium"] = ensure_float(maps[1])
                    metrics["AP_large"] = ensure_float(maps[2])
        except Exception as e:
            print(f"⚠️ 小目标 AP 提取跳过: {e}")

        return metrics
    except Exception as e:
        print(f"⚠️ 提取验证指标失败: {e}")
        return {
            "mAP50": 0.0,
            "mAP50_95": 0.0,
            "precision": 0.0,
            "recall": 0.0,
        }


def get_torch_device_string():
    device = BASE_CONFIG["device"]
    if isinstance(device, int):
        return f"cuda:{device}" if torch.cuda.is_available() else "cpu"
    return str(device)


def record_lightweight_metrics(model, model_name, batch_size=1, warmup=10, repeat=50):
    """
    记录轻量化相关指标：
    - params
    - flops
    - fps
    - 显存
    - CPU内存
    - 模型文件大小
    """
    torch_device = torch.device(get_torch_device_string())

    original_device = next(model.model.parameters()).device
    try:
        model.model.to(torch_device)
        model.model.eval()

        dummy = torch.randn(
            batch_size,
            3,
            BASE_CONFIG["imgsz"],
            BASE_CONFIG["imgsz"],
            device=torch_device
        )

        params, flops = "N/A", "N/A"
        raw_params_val = 0
        raw_flops_val = 0
        if THOP_AVAILABLE:
            try:
                raw_flops, raw_params = profile(model.model, inputs=(dummy,), verbose=False)
                flops, params = clever_format([raw_flops * 2, raw_params], "%.3f")
                raw_params_val = raw_params
                raw_flops_val = raw_flops * 2
            except Exception as e:
                print(f"⚠️ thop 统计失败: {e}")

        # 预热
        with torch.no_grad():
            for _ in range(warmup):
                _ = model.model(dummy)
            if torch.cuda.is_available():
                torch.cuda.synchronize()

        # 正式测速
        start = time.time()
        with torch.no_grad():
            for _ in range(repeat):
                _ = model.model(dummy)
            if torch.cuda.is_available():
                torch.cuda.synchronize()

        avg_time = (time.time() - start) / repeat
        fps = 1.0 / avg_time if avg_time > 0 else 0.0

        # 单帧推理延迟
        latency_ms = avg_time * 1000

        gpu_mem = 0.0
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(torch_device)
            with torch.no_grad():
                _ = model.model(dummy)
            torch.cuda.synchronize()
            gpu_mem = torch.cuda.max_memory_allocated(torch_device) / (1024 ** 2)

        cpu_mem = psutil.Process().memory_info().rss / (1024 ** 2)

        # 模型文件大小
        model_size_mb = 0.0
        try:
            if hasattr(model, 'ckpt_path') and model.ckpt_path:
                model_size_mb = Path(model.ckpt_path).stat().st_size / (1024 ** 2)
            elif hasattr(model, 'model') and hasattr(model.model, 'yaml_file'):
                pass
        except Exception:
            pass

        # 参数量（数值形式，方便后续分析）
        param_count = sum(p.numel() for p in model.model.parameters())

        return {
            "model_name": model_name,
            "params": params,
            "flops": flops,
            "param_count": param_count,
            "flops_val": raw_flops_val,
            "fps": round(fps, 2),
            "latency_ms": round(latency_ms, 2),
            "gpu_mem_mb": round(gpu_mem, 2),
            "cpu_mem_mb": round(cpu_mem, 2),
            "model_size_mb": round(model_size_mb, 2),
            "fps_note": f"forward_only_batch{batch_size}",
        }
    except Exception as e:
        print(f"⚠️ 轻量化指标记录失败: {e}")
        return {
            "model_name": model_name,
            "params": "N/A",
            "flops": "N/A",
            "param_count": 0,
            "flops_val": 0,
            "fps": 0.0,
            "latency_ms": 0.0,
            "gpu_mem_mb": 0.0,
            "cpu_mem_mb": 0.0,
            "model_size_mb": 0.0,
            "fps_note": f"failed_batch{batch_size}",
        }
    finally:
        model.model.to(original_device)


def generate_general_report(title, df, main_metric="mAP50_95", report_path=None, extra_lines=None):
    """
    生成通用文本报告
    """
    if df.empty:
        text = f"{title}\n\n没有可用数据，报告无法生成。"
        if report_path:
            write_text(report_path, text)
        return text

    lines = [title, "=" * len(title), ""]
    lines.append(f"共有 {len(df)} 组结果。")
    lines.append("")

    if main_metric in df.columns:
        tmp = df.copy()
        tmp[main_metric] = pd.to_numeric(tmp[main_metric], errors="coerce")
        tmp = tmp.dropna(subset=[main_metric])

        if not tmp.empty:
            best_row = tmp.loc[tmp[main_metric].idxmax()]
            lines.append(f"主指标: {main_metric}")
            lines.append(f"最优模型: {best_row.get('model_name', 'unknown')}")
            lines.append(f"{main_metric} = {best_row[main_metric]:.4f}")
            if "mAP50" in best_row:
                lines.append(f"mAP50 = {ensure_float(best_row['mAP50']):.4f}")
            if "precision" in best_row:
                lines.append(f"Precision = {ensure_float(best_row['precision']):.4f}")
            if "recall" in best_row:
                lines.append(f"Recall = {ensure_float(best_row['recall']):.4f}")
            if "fps" in best_row:
                lines.append(f"FPS = {best_row['fps']}")
            lines.append("")

    lines.append("结果表预览:")
    lines.append(df.to_string(index=False))
    lines.append("")

    if extra_lines:
        lines.extend(extra_lines)
        lines.append("")

    text = "\n".join(lines)
    if report_path:
        write_text(report_path, text)
    return text


def plot_bar_comparison(df, x_col, y_col, save_path, title="Comparison"):
    """
    柱状图绘制
    """
    try:
        tmp = df.copy()
        tmp[y_col] = pd.to_numeric(tmp[y_col], errors="coerce")
        tmp = tmp.dropna(subset=[y_col])

        if tmp.empty:
            return

        plt.figure(figsize=(10, 6))
        bars = plt.bar(tmp[x_col].astype(str), tmp[y_col])
        # 在柱子上标注数值
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width() / 2., height,
                     f'{height:.3f}', ha='center', va='bottom', fontsize=9)
        plt.title(title)
        plt.xlabel(x_col)
        plt.ylabel(y_col)
        plt.tight_layout()
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=200)
        plt.close()
        print(f"✅ 图表已保存: {save_path}")
    except Exception as e:
        print(f"⚠️ 图表绘制失败: {e}")


def plot_speed_accuracy_tradeoff(df, fps_col="fps", map_col="mAP50_95",
                                  label_col="model_name", save_path=None, title="Speed-Accuracy Tradeoff"):
    """
    绘制速度-精度权衡曲线
    """
    try:
        tmp = df.copy()
        tmp[fps_col] = pd.to_numeric(tmp[fps_col], errors="coerce")
        tmp[map_col] = pd.to_numeric(tmp[map_col], errors="coerce")
        tmp = tmp.dropna(subset=[fps_col, map_col])

        if tmp.empty:
            return

        fig, ax = plt.subplots(figsize=(10, 7))
        ax.scatter(tmp[fps_col], tmp[map_col], s=100, c='steelblue', zorder=5)

        for _, row in tmp.iterrows():
            ax.annotate(
                str(row[label_col]),
                (row[fps_col], row[map_col]),
                textcoords="offset points",
                xytext=(8, 8),
                fontsize=9,
            )

        ax.set_xlabel("FPS (frames per second)")
        ax.set_ylabel("mAP50-95")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()

        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=200)
        plt.close()
        print(f"✅ 速度-精度权衡图已保存: {save_path}")
    except Exception as e:
        print(f"⚠️ 速度-精度图绘制失败: {e}")


def calculate_f1_curve(val_results, conf_range=None):
    """
    基于 val_results 计算 F1-score 随置信度阈值变化的曲线，
    返回最优置信度阈值
    """
    try:
        if conf_range is None:
            conf_range = np.arange(0.05, 0.96, 0.05)

        f1_scores = []
        precisions = []
        recalls = []

        # 使用 ultralytics 的 val 结果
        # val_results.box 包含 p, r, f1 等信息
        if hasattr(val_results, 'curve') and hasattr(val_results, 'curves_results'):
            # ultralytics 新版 API
            curves = val_results.curves_results
            # curves_results 通常包含 [precision, recall, f1] vs conf
            if len(curves) >= 3:
                p_curve = curves[0][0]  # precision curve
                r_curve = curves[1][0]  # recall curve
                conf_vals = curves[0][1] if len(curves[0]) > 1 else conf_range

                for i, conf in enumerate(conf_vals[:len(p_curve)]):
                    p = p_curve[i] if i < len(p_curve) else 0
                    r = r_curve[i] if i < len(r_curve) else 0
                    f1 = 2 * p * r / (p + r + 1e-8)
                    f1_scores.append(f1)
                    precisions.append(p)
                    recalls.append(r)
                    if len(f1_scores) >= len(conf_range):
                        break

        if not f1_scores:
            # 简化版：基于 val 的 mp 和 mr 估算
            mp = ensure_float(getattr(val_results.box, "mp", 0.0))
            mr = ensure_float(getattr(val_results.box, "mr", 0.0))
            f1_default = 2 * mp * mr / (mp + mr + 1e-8)
            return {
                "best_conf": 0.25,
                "best_f1": f1_default,
                "f1_curve": [(0.25, f1_default)],
                "note": "简化估算，建议使用 ultralytics 验证的 P-R-F1 曲线"
            }

        best_idx = np.argmax(f1_scores)
        best_conf = conf_range[best_idx] if best_idx < len(conf_range) else 0.25

        return {
            "best_conf": float(best_conf),
            "best_f1": float(f1_scores[best_idx]),
            "f1_curve": list(zip(conf_range[:len(f1_scores)], f1_scores)),
            "note": "基于 F1-score 最大值确定最优置信度阈值"
        }
    except Exception as e:
        print(f"⚠️ F1 曲线计算失败: {e}")
        return {
            "best_conf": 0.25,
            "best_f1": 0.0,
            "f1_curve": [],
            "note": f"计算失败: {e}"
        }


def plot_ablation_bar(df, variant_col="variant", metric_cols=None, save_path=None, title="Ablation Study"):
    """
    绘制消融实验多指标对比柱状图
    """
    try:
        if metric_cols is None:
            metric_cols = ["mAP50_95", "mAP50", "precision", "recall"]

        tmp = df.copy()
        available_cols = [c for c in metric_cols if c in tmp.columns]
        if not available_cols:
            return

        fig, ax = plt.subplots(figsize=(14, 7))
        x = np.arange(len(tmp))
        width = 0.8 / len(available_cols)

        for i, col in enumerate(available_cols):
            tmp[col] = pd.to_numeric(tmp[col], errors="coerce")
            values = tmp[col].fillna(0).values
            bars = ax.bar(x + i * width, values, width, label=col)
            for bar in bars:
                height = bar.get_height()
                if height > 0:
                    ax.text(bar.get_x() + bar.get_width() / 2., height,
                            f'{height:.3f}', ha='center', va='bottom', fontsize=7)

        ax.set_xlabel("Variant")
        ax.set_ylabel("Score")
        ax.set_title(title)
        ax.set_xticks(x + width * (len(available_cols) - 1) / 2)
        ax.set_xticklabels(tmp[variant_col].astype(str), rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()

        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=200)
        plt.close()
        print(f"✅ 消融实验图已保存: {save_path}")
    except Exception as e:
        print(f"⚠️ 消融实验图绘制失败: {e}")


def plot_class_level_comparison(df, class_names=None, save_path=None, title="Class-Level AP Comparison"):
    """
    绘制类别级 AP 对比图
    """
    try:
        ap_cols = [c for c in df.columns if c.startswith("AP_") and not c.startswith("AP_small") and not c.startswith("AP_medium") and not c.startswith("AP_large")]
        if not ap_cols:
            return

        fig, ax = plt.subplots(figsize=(12, 6))
        variants = df.get("variant", df.get("model_name", pd.Series(["unknown"] * len(df)))).values
        x = np.arange(len(ap_cols))
        width = 0.8 / len(df)

        for i, (_, row) in enumerate(df.iterrows()):
            values = [ensure_float(row.get(c, 0)) for c in ap_cols]
            short_names = [c.replace("AP_", "").replace("_", " ") for c in ap_cols]
            ax.bar(x + i * width, values, width, label=str(variants[i]))

        ax.set_xlabel("Class")
        ax.set_ylabel("AP")
        ax.set_title(title)
        ax.set_xticks(x + width * (len(df) - 1) / 2)
        ax.set_xticklabels(short_names, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()

        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=200)
        plt.close()
        print(f"✅ 类别级对比图已保存: {save_path}")
    except Exception as e:
        print(f"⚠️ 类别级对比图绘制失败: {e}")
