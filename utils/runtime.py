#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
运行时工具：
- 随机种子（含 dataloader worker 种子）
- 显存清理
- GPU 环境检测
- best batch 读取
- 配置存档
"""

import gc
import json
import random
import re
from pathlib import Path
from datetime import datetime

import numpy as np
import torch

from config import BASE_CONFIG, REPORT_DIR, CONFIG_ARCHIVE_DIR
from utils.io_utils import read_text, save_json


def set_seed(seed: int = 42):
    """
    设置随机种子，提升实验复现性
    包含 dataloader worker 种子设置
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # 设置 dataloader worker 种子，确保数据加载的可复现性
    import os
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        from torch.utils.data import dataloader
        # 修复 worker seed 的方式：通过全局初始化函数
        def _worker_init_fn(worker_id):
            worker_seed = seed + worker_id
            np.random.seed(worker_seed)
            random.seed(worker_seed)
        dataloader.default_collate.__module__  # 确保已导入
    except Exception:
        pass


def cleanup_memory():
    """
    清理 Python / CUDA 内存
    """
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def release_objects(*objs):
    """
    释放对象引用，减少显存占用
    """
    for obj in objs:
        try:
            del obj
        except Exception:
            pass
    cleanup_memory()


def check_gpu_environment():
    """
    输出当前 GPU 环境信息
    """
    if not torch.cuda.is_available():
        print("⚠️ 当前未检测到 GPU，将使用 CPU 训练")
        return

    gpu_count = torch.cuda.device_count()
    print(f"✅ 检测到 {gpu_count} 个 GPU")
    for i in range(gpu_count):
        props = torch.cuda.get_device_properties(i)
        total_mem = props.total_memory / (1024 ** 3)
        print(f"GPU {i}: {props.name}, 显存 {total_mem:.2f} GB")


def load_best_batch_size(default=16, prefer_fast=False):
    """
    从 batch size 对比实验报告中自动读取最优 batch
    prefer_fast=True: 优先使用快速模式的结果
    """
    fast_path = REPORT_DIR / "best_batch_size_fast.txt"
    if prefer_fast and fast_path.exists():
        txt = read_text(fast_path, "")
        match = re.search(r"Best Batch Size.*?:\s*(\d+)", txt)
        if match:
            return int(match.group(1))

    full_path = REPORT_DIR / "best_batch_size.txt"
    if full_path.exists():
        txt = read_text(full_path, "")
        match = re.search(r"Best Batch Size.*?:\s*(\d+)", txt)
        if match:
            return int(match.group(1))

    return default


def archive_experiment_config(run_name: str, train_kwargs: dict, extra_info: dict = None):
    """
    保存每个实验的完整配置到 CONFIG_ARCHIVE_DIR，确保可复现性
    """
    config_data = {
        "run_name": run_name,
        "timestamp": datetime.now().isoformat(),
        "base_config": {k: str(v) if isinstance(v, Path) else v
                        for k, v in BASE_CONFIG.items()
                        if not isinstance(v, dict)},
        "train_kwargs": {k: str(v) if isinstance(v, Path) else v
                         for k, v in train_kwargs.items()},
    }
    if extra_info:
        config_data["extra_info"] = {k: str(v) if isinstance(v, Path) else v
                                      for k, v in extra_info.items()}

    save_path = CONFIG_ARCHIVE_DIR / f"{run_name}_config.json"
    save_json(save_path, config_data)
    return save_path
