#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
通用推理脚本
支持：
- 图片
- 视频
- 文件夹
"""

import argparse
from pathlib import Path
from ultralytics import YOLO

from config import BASE_CONFIG, PREDICT_DIR


def parse_args():
    parser = argparse.ArgumentParser(description="YOLO 非机动车头盔检测推理脚本")
    parser.add_argument("--weights", type=str, required=True, help="模型权重路径")
    parser.add_argument("--source", type=str, required=True, help="图片/视频/文件夹路径")
    parser.add_argument("--conf", type=float, default=BASE_CONFIG["infer_conf"], help="置信度阈值")
    parser.add_argument("--iou", type=float, default=BASE_CONFIG["infer_iou"], help="NMS IoU 阈值")
    parser.add_argument("--imgsz", type=int, default=BASE_CONFIG["imgsz"], help="推理尺寸")
    parser.add_argument("--device", type=str, default=str(BASE_CONFIG["device"]), help="推理设备")
    parser.add_argument("--save_txt", action="store_true", help="是否保存 txt 检测结果")
    return parser.parse_args()


def main():
    args = parse_args()
    model = YOLO(args.weights)

    save_dir = PREDICT_DIR / "cli_predict"
    save_dir.mkdir(parents=True, exist_ok=True)

    results = model.predict(
        source=args.source,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        device=args.device,
        save=True,
        save_txt=args.save_txt,
        save_conf=True,
        line_width=1,
        show=False,
        project=str(PREDICT_DIR),
        name="cli_predict",
        exist_ok=True,
    )

    print("=" * 60)
    print("✅ 推理完成")
    print(f"输入源: {args.source}")
    print(f"输出目录: {save_dir}")
    print(f"结果数量: {len(results)}")
    print("=" * 60)


if __name__ == "__main__":
    main()
