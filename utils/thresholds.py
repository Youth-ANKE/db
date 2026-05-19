#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""置信度阈值选择工具。"""

from __future__ import annotations

from typing import Iterable

import numpy as np
from ultralytics import YOLO

from config import BASE_CONFIG
from utils.metrics import ensure_float


def f1_from_pr(precision: float, recall: float) -> float:
    return 2 * precision * recall / (precision + recall + 1e-12)


def scan_conf_threshold(weights: str, split: str = "val", conf_values: Iterable[float] | None = None) -> dict:
    """逐阈值调用 model.val，选择 F1 最大的置信度阈值。

    这比固定 conf=0.6 更符合目标检测论文/工程实践：阈值应由验证集 P-R/F1 权衡决定，
    然后在 test 集只报告最终结果，避免把测试集用于调参。
    """
    if conf_values is None:
        conf_values = np.arange(0.05, 0.96, 0.05)

    model = YOLO(str(weights))
    rows = []
    best = {"best_conf": 0.25, "best_f1": -1.0, "precision": 0.0, "recall": 0.0}

    for conf in conf_values:
        res = model.val(
            data=BASE_CONFIG["data"],
            split=split,
            imgsz=BASE_CONFIG["imgsz"],
            device=BASE_CONFIG["device"],
            conf=float(conf),
            iou=BASE_CONFIG.get("infer_iou", 0.45),
            verbose=False,
            plots=False,
        )
        p = ensure_float(getattr(res.box, "mp", 0.0))
        r = ensure_float(getattr(res.box, "mr", 0.0))
        f1 = f1_from_pr(p, r)
        row = {"conf": round(float(conf), 3), "precision": p, "recall": r, "f1": f1}
        rows.append(row)
        if f1 > best["best_f1"]:
            best.update({"best_conf": row["conf"], "best_f1": f1, "precision": p, "recall": r})

    best["curve"] = rows
    best["note"] = f"best conf selected on {split} split by maximum F1"
    return best
