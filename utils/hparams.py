#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""实验超参数读写工具。

把 batch / lr / optimizer / augmentation 参数从搜索实验中落盘，后续基线、增强、注意力、消融实验统一读取，避免“调参实验做了但未被后续实验使用”。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from config import BASE_CONFIG, REPORT_DIR
from utils.io_utils import load_json, save_json

BEST_HPARAMS_PATH = REPORT_DIR / "best_hyperparams.json"


def _default_hparams() -> Dict[str, Any]:
    return {
        "batch": BASE_CONFIG.get("batch", 16),
        "lr0": BASE_CONFIG.get("lr0", 0.01),
        "optimizer": BASE_CONFIG.get("optimizer", "auto"),
        "mosaic": BASE_CONFIG.get("aug", {}).get("mosaic", 0.5),
        "mixup": BASE_CONFIG.get("aug", {}).get("mixup", 0.2),
        "source": {},
    }


def load_best_hparams(default: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """读取最优超参数；不存在时返回项目默认值。"""
    data = _default_hparams()
    if default:
        data.update(default)
    if BEST_HPARAMS_PATH.exists():
        saved = load_json(BEST_HPARAMS_PATH, {})
        if isinstance(saved, dict):
            data.update(saved)
    return data


def update_best_hparams(source: str, **kwargs: Any) -> Dict[str, Any]:
    """增量更新最优超参数，并记录来源实验。"""
    data = load_best_hparams()
    src = data.setdefault("source", {})
    for key, value in kwargs.items():
        data[key] = value
        src[key] = source
    save_json(BEST_HPARAMS_PATH, data)
    return data


def build_train_overrides(use_aug: bool = False, no_aug: bool = False) -> Dict[str, Any]:
    """生成后续实验统一使用的训练参数。

    - no_aug=True: 完全关闭增强，用于模型对比和原始基线。
    - use_aug=True: 使用增强配置，并把搜索到的 mosaic/mixup 覆盖进去。
    """
    hp = load_best_hparams()
    kwargs: Dict[str, Any] = {
        "batch": int(hp.get("batch", BASE_CONFIG.get("batch", 16))),
    }
    if hp.get("lr0") is not None:
        kwargs["lr0"] = float(hp.get("lr0"))
    if hp.get("optimizer") not in (None, "", "auto"):
        kwargs["optimizer"] = str(hp.get("optimizer"))

    if no_aug:
        kwargs.update(BASE_CONFIG["no_aug"])
    elif use_aug:
        aug = dict(BASE_CONFIG["aug"])
        if "mosaic" in hp:
            aug["mosaic"] = float(hp["mosaic"])
        if "mixup" in hp:
            aug["mixup"] = float(hp["mixup"])
        kwargs.update(aug)
    return kwargs
