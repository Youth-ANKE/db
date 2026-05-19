#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""最优模型/权重选择工具。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd

from config import BASE_CONFIG, CSV_DIR, REPORT_DIR, get_best_baseline_model
from utils.io_utils import load_json


@dataclass
class ModelCandidate:
    variant: str
    csv_path: Path
    run_name: str


def candidate_project_dirs() -> list[Path]:
    return [Path(BASE_CONFIG["project"]), Path("runs/detect/runs/train"), Path("runs/train")]


def experiment_candidates(baseline: Optional[str] = None, include_position: bool = False) -> list[ModelCandidate]:
    baseline = baseline or get_best_baseline_model()
    cands = [
        ModelCandidate("baseline", CSV_DIR / "baseline_metrics.csv", f"baseline_{baseline}"),
        ModelCandidate("augmented", CSV_DIR / "augmented_metrics.csv", f"augmented_{baseline}"),
        ModelCandidate("ca_no_aug", CSV_DIR / "ca_attention_no_aug_metrics.csv", f"ca_attention_no_aug_{baseline}"),
    ]
    for attn in ["se", "cbam", "ca", "sa", "eca", "simam", "casa"]:
        cands.append(ModelCandidate(attn, CSV_DIR / f"{attn}_attention_metrics.csv", f"{attn}_attention_{baseline}"))
    if include_position:
        for pos in BASE_CONFIG.get("attention_positions", ["backbone_last", "neck_first", "both"]):
            cands.append(ModelCandidate(f"ca_pos_{pos}", CSV_DIR / f"ca_pos_{pos}_metrics.csv", f"ca_pos_{pos}_{baseline}"))
    return cands


def find_weight_for_run(run_name: str) -> Optional[Path]:
    for proj in candidate_project_dirs():
        p = proj / run_name / "weights" / "best.pt"
        if p.exists():
            return p
    # 兼容 exist_ok=True 时 run_name 目录带后缀的情况
    for proj in candidate_project_dirs():
        if not proj.exists():
            continue
        for run_dir in sorted(proj.glob(f"{run_name}*")):
            p = run_dir / "weights" / "best.pt"
            if p.exists():
                return p
    return None


def _read_map(csv_path: Path) -> Optional[float]:
    if not csv_path.exists():
        return None
    try:
        df = pd.read_csv(csv_path)
        if df.empty:
            return None
        col = "mAP50_95" if "mAP50_95" in df.columns else "mAP50-95"
        if col not in df.columns:
            return None
        return float(pd.to_numeric(df.iloc[0][col], errors="coerce"))
    except Exception:
        return None


def select_best_weight(require_exists: bool = True, include_position: bool = False) -> dict:
    """基于验证集 mAP50_95 选择最优已训练权重。"""
    best = {"variant": None, "weight": None, "mAP50_95": -1.0, "run_name": None, "baseline": get_best_baseline_model()}
    for cand in experiment_candidates(best["baseline"], include_position=include_position):
        score = _read_map(cand.csv_path)
        if score is None:
            continue
        weight = find_weight_for_run(cand.run_name)
        if require_exists and weight is None:
            continue
        if score > best["mAP50_95"]:
            best.update({"variant": cand.variant, "weight": str(weight) if weight else None, "mAP50_95": score, "run_name": cand.run_name})

    # final_test_summary 优先用于 UI/API：它是验证集选模后在 test 上确认的结果
    summary_path = REPORT_DIR / "final_test_summary.json"
    summary = load_json(summary_path, {})
    if isinstance(summary, dict) and summary.get("best_weight"):
        p = Path(summary["best_weight"])
        if (not require_exists) or p.exists():
            best.update({
                "variant": summary.get("best_variant", best["variant"]),
                "weight": str(p),
                "mAP50_95": summary.get("best_mAP50_95", best["mAP50_95"]),
                "baseline": summary.get("baseline_model", best["baseline"]),
            })
    return best


def default_model_weight() -> str:
    """返回可用于推理的权重；若无训练权重则使用当前基线的官方预训练权重。"""
    selected = select_best_weight(require_exists=True)
    if selected.get("weight"):
        return selected["weight"]
    baseline = get_best_baseline_model()
    return BASE_CONFIG["model_registry"].get(baseline, "yolov8n.pt")
