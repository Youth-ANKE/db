#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
跟踪指标计算工具
功能：
- MOTA (Multiple Object Tracking Accuracy)
- MOTP (Multiple Object Tracking Precision)
- ID 切换次数
- 头盔佩戴率统计
"""

from pathlib import Path
from collections import defaultdict
import numpy as np


def calculate_mota(gt_tracks, pred_tracks, iou_threshold=0.5):
    """
    计算 MOTA (Multiple Object Tracking Accuracy)
    
    参数:
        gt_tracks: dict, {frame_id: {track_id: bbox}} 真值轨迹
        pred_tracks: dict, {frame_id: {track_id: bbox}} 预测轨迹
        iou_threshold: float, IoU 阈值
    
    返回:
        dict: MOTA, FN, FP, IDSW, num_gt
    """
    total_gt = 0
    total_fp = 0
    total_fn = 0
    total_idsw = 0
    last_match = {}  # gt_id -> pred_id 的上一次匹配

    for frame_id in sorted(gt_tracks.keys()):
        gt_bboxes = gt_tracks[frame_id]
        pred_bboxes = pred_tracks.get(frame_id, {})

        total_gt += len(gt_bboxes)

        # 计算 IoU 矩阵
        gt_ids = list(gt_bboxes.keys())
        pred_ids = list(pred_bboxes.keys())

        if not gt_ids:
            total_fp += len(pred_ids)
            continue
        if not pred_ids:
            total_fn += len(gt_ids)
            continue

        iou_matrix = np.zeros((len(gt_ids), len(pred_ids)))
        for i, gid in enumerate(gt_ids):
            for j, pid in enumerate(pred_ids):
                iou_matrix[i, j] = bbox_iou(gt_bboxes[gid], pred_bboxes[pid])

        # 贪心匹配
        matched_gt = set()
        matched_pred = set()
        matches = []

        while True:
            if iou_matrix.size == 0:
                break
            max_idx = np.unravel_index(np.argmax(iou_matrix), iou_matrix.shape)
            max_val = iou_matrix[max_idx]
            if max_val < iou_threshold:
                break
            i, j = max_idx
            matches.append((gt_ids[i], pred_ids[j]))
            matched_gt.add(i)
            matched_pred.add(j)
            iou_matrix[i, :] = -1
            iou_matrix[:, j] = -1

        # 统计 ID 切换
        for gt_id, pred_id in matches:
            if gt_id in last_match and last_match[gt_id] != pred_id:
                total_idsw += 1
            last_match[gt_id] = pred_id

        total_fn += len(gt_ids) - len(matches)
        total_fp += len(pred_ids) - len(matches)

    mota = 1.0 - (total_fn + total_fp + total_idsw) / max(total_gt, 1)

    return {
        "MOTA": round(mota, 4),
        "FN": total_fn,
        "FP": total_fp,
        "IDSW": total_idsw,
        "num_gt": total_gt,
    }


def calculate_motp(gt_tracks, pred_tracks, iou_threshold=0.5):
    """
    计算 MOTP (Multiple Object Tracking Precision)
    """
    total_iou = 0.0
    total_matches = 0

    for frame_id in sorted(gt_tracks.keys()):
        gt_bboxes = gt_tracks[frame_id]
        pred_bboxes = pred_tracks.get(frame_id, {})

        gt_ids = list(gt_bboxes.keys())
        pred_ids = list(pred_bboxes.keys())

        if not gt_ids or not pred_ids:
            continue

        iou_matrix = np.zeros((len(gt_ids), len(pred_ids)))
        for i, gid in enumerate(gt_ids):
            for j, pid in enumerate(pred_ids):
                iou_matrix[i, j] = bbox_iou(gt_bboxes[gid], pred_bboxes[pid])

        # 贪心匹配
        used_gt = set()
        used_pred = set()
        while True:
            if iou_matrix.size == 0:
                break
            max_idx = np.unravel_index(np.argmax(iou_matrix), iou_matrix.shape)
            max_val = iou_matrix[max_idx]
            if max_val < iou_threshold:
                break
            i, j = max_idx
            if i not in used_gt and j not in used_pred:
                total_iou += max_val
                total_matches += 1
                used_gt.add(i)
                used_pred.add(j)
            iou_matrix[i, :] = -1
            iou_matrix[:, j] = -1

    motp = total_iou / max(total_matches, 1)

    return {
        "MOTP": round(motp, 4),
        "total_matches": total_matches,
    }


def bbox_iou(box1, box2):
    """
    计算两个 bbox 的 IoU
    box 格式: [x1, y1, x2, y2]
    """
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])
    union = area1 + area2 - inter

    return inter / max(union, 1e-8)


def calculate_helmet_wearing_rate(detections_per_frame, class_names=None):
    """
    统计视频中的头盔佩戴率。

    detections_per_frame: list[list]
        每帧检测结果，元素格式为 [class_id, conf, x1, y1, x2, y2]。
    class_names: list[str]
        数据集类别名。函数按类别名识别 "No Helmet Rider" 与 "Wear Helmet Rider"，
        不再硬编码类别编号，避免 data.yaml 类别顺序变化导致统计错误。
    """
    if class_names is None:
        try:
            from config import BASE_CONFIG
            class_names = BASE_CONFIG.get("class_names", [])
        except Exception:
            class_names = []

    def name_of(cls_id: int) -> str:
        if 0 <= cls_id < len(class_names):
            return str(class_names[cls_id]).strip()
        return f"class_{cls_id}"

    total_frames = len(detections_per_frame)
    total_riders = 0
    wearing_helmet_riders = 0
    no_helmet_riders = 0
    total_helmet_boxes = 0
    total_vehicle = 0
    per_frame_rates = []

    for frame_dets in detections_per_frame:
        frame_riders = 0
        frame_wearing = 0
        for det in frame_dets:
            cls_id = int(det[0])
            cname = name_of(cls_id).lower()
            if cname == "wear helmet rider":
                frame_riders += 1
                frame_wearing += 1
            elif cname == "no helmet rider":
                frame_riders += 1
            elif cname in {"helmet", "wear helmet person"}:
                total_helmet_boxes += 1
            elif cname in {"vehicle", "non-motor", "non_motor", "non motor"}:
                total_vehicle += 1

        total_riders += frame_riders
        wearing_helmet_riders += frame_wearing
        no_helmet_riders += max(frame_riders - frame_wearing, 0)
        per_frame_rates.append(frame_wearing / frame_riders if frame_riders else 0.0)

    rider_wearing_rate = wearing_helmet_riders / max(total_riders, 1)

    return {
        "total_frames": total_frames,
        "total_riders": total_riders,
        "wearing_helmet_riders": wearing_helmet_riders,
        "no_helmet_riders": no_helmet_riders,
        "rider_helmet_wearing_rate": round(rider_wearing_rate, 4),
        "total_helmet_boxes": total_helmet_boxes,
        "total_vehicle": total_vehicle,
        "avg_frame_wearing_rate": round(float(np.mean(per_frame_rates)), 4) if per_frame_rates else 0.0,
        "per_frame_rates": per_frame_rates,
        "class_mapping_note": "rate = Wear Helmet Rider / (Wear Helmet Rider + No Helmet Rider), matched by class names",
    }

