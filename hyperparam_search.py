#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
系统超参数优化脚本（重构版）
功能：
- 学习率网格搜索
- Mosaic/Mixup 概率搜索
- 优化器对比
- 综合最优参数搜索
- 保存完整搜索结果
"""

import itertools
import gc
import time
from pathlib import Path
import pandas as pd
import torch
from ultralytics import YOLO
from config import BASE_CONFIG, CSV_DIR, REPORT_DIR, get_best_baseline_model
from utils.runtime import set_seed, archive_experiment_config
from utils.io_utils import write_text
from utils.hparams import update_best_hparams
from utils.metrics import get_metric_from_val


def grid_search_lr_mosaic(fast=True):
    """
    网格搜索学习率和 mosaic 概率
    """
    set_seed(42)
    lr_values = BASE_CONFIG["lr_search_values"]
    mosaic_values = BASE_CONFIG["mosaic_search_values"]
    best_map = 0.0
    best_cfg = {}
    device = BASE_CONFIG["device"]
    results_list = []

    epochs = 30 if fast else 50

    for lr, mosaic in itertools.product(lr_values, mosaic_values):
        model = YOLO(BASE_CONFIG["model_registry"].get(get_best_baseline_model(), "yolov8n.pt"))
        try:
            train_kwargs = {
                "data": BASE_CONFIG["data"],
                "epochs": epochs,
                "lr0": lr,
                "mosaic": mosaic,
                "device": device,
                "name": f"search_lr{lr}_mosaic{mosaic}",
                "exist_ok": True,
                "project": BASE_CONFIG["project"],
                "imgsz": BASE_CONFIG["imgsz"],
                "batch": BASE_CONFIG["batch"],
            }
            archive_experiment_config(f"search_lr{lr}_mosaic{mosaic}", train_kwargs)

            train_results = model.train(**train_kwargs)

            # 提取 mAP50-95
            map_val = 0.0
            try:
                if hasattr(train_results, 'results_dict'):
                    map_val = train_results.results_dict.get("metrics/mAP50-95(B)", 0.0)
                if map_val == 0.0:
                    # 尝试从 val 获取
                    val_results = model.val(data=BASE_CONFIG["data"], device=device, verbose=False)
                    map_val = float(val_results.box.map)
            except Exception:
                pass

            results_list.append({
                "lr": lr,
                "mosaic": mosaic,
                "mAP50_95": map_val,
                "status": "ok",
            })

            if map_val > best_map:
                best_map = map_val
                best_cfg = {"lr0": lr, "mosaic": mosaic}

            print(f"lr={lr}, mosaic={mosaic}, mAP50-95={map_val:.4f}")

        except Exception as e:
            print(f"⚠️ lr={lr}, mosaic={mosaic} 训练失败: {e}")
            results_list.append({
                "lr": lr, "mosaic": mosaic, "mAP50_95": 0.0, "status": f"failed: {e}",
            })
        finally:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # 保存搜索结果
    df = pd.DataFrame(results_list)
    csv_path = CSV_DIR / "hyperparam_search_lr_mosaic.csv"
    df.to_csv(csv_path, index=False)

    result_text = f"最佳配置: {best_cfg}, mAP50-95={best_map:.4f}"
    write_text(REPORT_DIR / "hyperparam_search_best.txt", result_text)
    if best_cfg:
        update_best_hparams("grid_search_lr_mosaic", **best_cfg)
    print(f"✅ {result_text}")

    return best_cfg, best_map


def comprehensive_search(fast=True):
    """
    综合超参数搜索：学习率 + 优化器 + mosaic + mixup
    """
    set_seed(42)
    device = BASE_CONFIG["device"]
    epochs = 20 if fast else 50

    lr_values = BASE_CONFIG["lr_search_values"][:3]  # 减少搜索空间
    optimizers = BASE_CONFIG["optimizer_search_values"]
    mosaic_values = [0.3, 0.5]
    mixup_values = [0.1, 0.2]

    best_map = 0.0
    best_cfg = {}
    results_list = []

    total = len(lr_values) * len(optimizers) * len(mosaic_values) * len(mixup_values)
    count = 0

    for lr, opt, mosaic, mixup in itertools.product(lr_values, optimizers, mosaic_values, mixup_values):
        count += 1
        model = YOLO(BASE_CONFIG["model_registry"].get(get_best_baseline_model(), "yolov8n.pt"))
        try:
            print(f"\n[{count}/{total}] lr={lr}, opt={opt}, mosaic={mosaic}, mixup={mixup}")
            train_kwargs = {
                "data": BASE_CONFIG["data"],
                "epochs": epochs,
                "lr0": lr,
                "optimizer": opt,
                "mosaic": mosaic,
                "mixup": mixup,
                "device": device,
                "name": f"comprehensive_lr{lr}_{opt}_m{mosaic}_x{mixup}",
                "exist_ok": True,
                "project": BASE_CONFIG["project"],
                "imgsz": BASE_CONFIG["imgsz"],
                "batch": BASE_CONFIG["batch"],
            }
            archive_experiment_config(f"comprehensive_lr{lr}_{opt}_m{mosaic}_x{mixup}", train_kwargs)

            train_results = model.train(**train_kwargs)

            map_val = 0.0
            try:
                val_results = model.val(data=BASE_CONFIG["data"], device=device, verbose=False)
                map_val = float(val_results.box.map)
            except Exception:
                pass

            results_list.append({
                "lr": lr, "optimizer": opt, "mosaic": mosaic, "mixup": mixup,
                "mAP50_95": map_val, "status": "ok",
            })

            if map_val > best_map:
                best_map = map_val
                best_cfg = {"lr0": lr, "optimizer": opt, "mosaic": mosaic, "mixup": mixup}

            print(f"  -> mAP50-95={map_val:.4f}")

        except Exception as e:
            print(f"⚠️ 训练失败: {e}")
            results_list.append({
                "lr": lr, "optimizer": opt, "mosaic": mosaic, "mixup": mixup,
                "mAP50_95": 0.0, "status": f"failed: {e}",
            })
        finally:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    df = pd.DataFrame(results_list)
    csv_path = CSV_DIR / "comprehensive_hyperparam_search.csv"
    df.to_csv(csv_path, index=False)

    result_text = f"综合搜索最佳配置: {best_cfg}, mAP50-95={best_map:.4f}"
    write_text(REPORT_DIR / "comprehensive_search_best.txt", result_text)
    if best_cfg:
        update_best_hparams("comprehensive_search", **best_cfg)
    print(f"\n✅ {result_text}")

    return best_cfg, best_map


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["lr_mosaic", "comprehensive"], default="lr_mosaic")
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()

    if args.mode == "lr_mosaic":
        grid_search_lr_mosaic(fast=args.fast)
    elif args.mode == "comprehensive":
        comprehensive_search(fast=args.fast)
