#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
全局配置文件（最终版）
所有实验使用统一配置，确保公平对比

参考文献：
[1] Ultralytics YOLOv8: https://docs.ultralytics.com/
[2] Loshchilov I, Hutter F. Decoupled Weight Decay Regularization[J]. ICLR 2019.
[3] Bochkovskiy A, Wang C Y, Liao H Y M. YOLOv4: Optimal Speed and Accuracy of Object Detection[J]. arXiv:2004.10934, 2020.
"""

from pathlib import Path
import warnings
import yaml
import torch

warnings.filterwarnings("ignore")

# =========================================================
# 路径配置
# =========================================================
BASE_DIR = Path(__file__).resolve().parent

RESULT_DIR = BASE_DIR / "experiment_results"
CSV_DIR = RESULT_DIR / "csv"
PLOT_DIR = RESULT_DIR / "plots"
REPORT_DIR = RESULT_DIR / "reports"
PREDICT_DIR = RESULT_DIR / "predictions"
CHECKPOINT_DIR = BASE_DIR / "checkpoints"
CONFIG_ARCHIVE_DIR = RESULT_DIR / "configs"
TRACK_DIR = RESULT_DIR / "tracking"

for d in [RESULT_DIR, CSV_DIR, PLOT_DIR, REPORT_DIR, PREDICT_DIR, CHECKPOINT_DIR, CONFIG_ARCHIVE_DIR, TRACK_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# =========================================================
# 数据集 YAML 自动查找与校验
# =========================================================
def auto_detect_dataset_yaml() -> str:
    candidates = [
        BASE_DIR / "my-data.yaml",
        BASE_DIR / "data.yaml",
    ]
    for p in candidates:
        if p.exists():
            print(f"✅ 已找到数据集配置文件: {p}")
            return str(p)
    raise FileNotFoundError("未找到数据集 YAML，请确认 my-data.yaml 是否存在。")


def _resolve_path(path_str: str, root: Path, yaml_dir: Path) -> Path:
    p = Path(path_str)
    if p.is_absolute():
        return p
    candidates = [root / p, yaml_dir / p, BASE_DIR / p]
    for c in candidates:
        if c.exists():
            return c.resolve()
    return candidates[0].resolve()


def validate_dataset_yaml(yaml_path: str) -> bool:
    yaml_path = Path(yaml_path)
    if not yaml_path.exists():
        raise FileNotFoundError(f"数据集 YAML 不存在: {yaml_path}")

    with open(yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    required_keys = ["train", "val", "nc", "names"]
    missing = [k for k in required_keys if k not in cfg]
    if missing:
        raise ValueError(f"数据集 YAML 缺少必要字段: {missing}")

    dataset_root = yaml_path.parent
    if "path" in cfg and cfg["path"] is not None:
        dataset_root = _resolve_path(str(cfg["path"]), yaml_path.parent, yaml_path.parent)

    for split in ["train", "val", "test"]:
        if split in cfg and cfg[split] is not None:
            real_path = _resolve_path(str(cfg[split]), dataset_root, yaml_path.parent)
            if not real_path.exists():
                print(f"⚠️ 警告: {split} 路径不存在: {real_path}")

    names = cfg["names"]
    nc = int(cfg["nc"])
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=lambda x: int(x))]
    if len(names) != nc:
        raise ValueError(f"类别数不匹配: nc={nc}, len(names)={len(names)}")

    print(f"✅ 数据集 YAML 校验通过，共 {nc} 类：{names}")
    return True


DATA_YAML = auto_detect_dataset_yaml()
validate_dataset_yaml(DATA_YAML)

# 从数据集 YAML 中提取类别名
with open(DATA_YAML, "r", encoding="utf-8") as f:
    _data_cfg = yaml.safe_load(f)
CLASS_NAMES = _data_cfg["names"]
if isinstance(CLASS_NAMES, dict):
    CLASS_NAMES = [CLASS_NAMES[k] for k in sorted(CLASS_NAMES, key=lambda x: int(x))]
CLASS_NAMES = [str(x).strip() for x in CLASS_NAMES]


# =========================================================
# 统一训练配置（所有实验完全相同）
# 参考文献：
# [1] Ultralytics YOLOv8 Documentation
# [2] Loshchilov I, Hutter F. Decoupled Weight Decay Regularization[J]. ICLR 2019.
# =========================================================
BASE_CONFIG = {
    # 数据
    "data": DATA_YAML,

    # 训练（统一配置）
    "epochs": 100,
    "imgsz": 640,
    "batch": 16,
    "lr0": 0.01,
    "optimizer": "auto",
    "workers": 4,
    "patience": 20,
    "seed": 42,
    "amp": True,
    "save": True,
    "exist_ok": True,

    # 设备
    "device": 0 if torch.cuda.is_available() else "cpu",

    # 输出目录
    "project": "runs/train",

    # 推理默认参数（将由F1-score自动优化）
    "infer_conf": 0.25,  # 后续由验证集 F1 曲线/阈值扫描确定部署值，不固定使用 0.6
    "infer_iou": 0.45,

    # 类别名称（从数据集YAML自动提取）
    "class_names": CLASS_NAMES,

    # 加强版数据增强（针对头盔小目标优化）
    # 参考文献 [3]: YOLOv4 数据增强方法
    "aug": {
        "hsv_h": 0.02,
        "hsv_s": 0.5,
        "hsv_v": 0.4,
        "degrees": 10.0,
        "translate": 0.1,
        "scale": 0.2,
        "shear": 5.0,
        "perspective": 0.0005,
        "flipud": 0.0,
        "fliplr": 0.5,
        "mosaic": 0.5,
        "mixup": 0.2,
        "copy_paste": 0.1,
    },

    # 完全关闭增强的基线配置
    "no_aug": {
        "hsv_h": 0.0, "hsv_s": 0.0, "hsv_v": 0.0,
        "degrees": 0.0, "translate": 0.0, "scale": 0.0,
        "shear": 0.0, "perspective": 0.0,
        "flipud": 0.0, "fliplr": 0.0,
        "mosaic": 0.0, "mixup": 0.0, "copy_paste": 0.0,
    },

    # 模型配置
    "model_registry": {
        "yolov5n": "yolov5nu.pt",
        "yolov8n": "yolov8n.pt",
        "yolo11n": "yolo11n.pt",
    },

    # 注意力模块可选
    "attention_registry": ["none", "se", "cbam", "ca", "sa", "eca", "simam", "casa"],

    # 注意力插入位置选项
    "attention_positions": ["backbone_last", "neck_first", "both"],

    # 损失权重
    "cls_loss": 1.0,
    "box_loss": 0.05,

    # ========== 快速搜索模式配置 ==========
    "fast_mode": {
        "epochs": 50,
        "patience": 10,
        "save": True,
        "plots": True,
        "exist_ok": True,
        "verbose": True,
    },

    # 快速搜索时待测的 batch size 列表
    "batch_sizes_for_search": [8, 16, 32, 64, 128],

    # ========== 超参数搜索配置 ==========
    "lr_search_values": [0.001, 0.005, 0.01, 0.02],
    "optimizer_search_values": ["SGD", "Adam", "AdamW"],
    "mosaic_search_values": [0.3, 0.5, 0.7],
    "mixup_search_values": [0.1, 0.2, 0.3],

    # ========== 小目标 AP 尺寸阈值（COCO 标准）==========
    "small_target_area": 32 ** 2,
    "medium_target_area": 96 ** 2,
}


# =========================================================
# 最优基线模型追踪（模型对比实验后自动更新）
# =========================================================
BEST_BASELINE_PATH = REPORT_DIR / "best_baseline_model.txt"


def get_best_baseline_model(default="yolov8n") -> str:
    """从模型对比实验结果中读取最优基线模型名称"""
    if BEST_BASELINE_PATH.exists():
        txt = BEST_BASELINE_PATH.read_text(encoding="utf-8")
        for line in txt.strip().split("\n"):
            if line.startswith("Best Baseline Model:"):
                model_name = line.split(":")[-1].strip()
                if model_name in BASE_CONFIG["model_registry"]:
                    return model_name
    return default


def save_best_baseline_model(model_name: str, mAP50_95: float, fps: float = 0.0):
    """保存最优基线模型信息"""
    lines = [
        f"Best Baseline Model: {model_name}",
        f"mAP50_95: {mAP50_95:.4f}",
        f"FPS: {fps:.2f}",
        f"Timestamp: {__import__('datetime').datetime.now().isoformat()}",
    ]
    BEST_BASELINE_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"✅ 最优基线模型已保存: {model_name} (mAP50_95={mAP50_95:.4f})")
