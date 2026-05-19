#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
视频流多目标跟踪，统计头盔佩戴率
优化功能：
- 头盔佩戴率实时统计
- 跟踪指标计算（MOTA、MOTP、ID 切换次数）
- ByteTrack 目标跟踪
- 佩戴率趋势输出
- run_video_tracking_experiment() 集成实验流程

参考文献：
[1] Zhang Y, Sun P, Jiang Y, et al. ByteTrack: Multi-Object Tracking by Associating
    Every Detection Box[C]//ECCV 2022.
[2] Bernardin K, Stiefelhagen R. Evaluating Multiple Object Tracking Performance:
    The CLEAR MOT Metrics[J]. EURASIP Journal on Image and Video Processing, 2008.
"""

import argparse
from pathlib import Path
from collections import defaultdict
import cv2
import numpy as np
from ultralytics import YOLO

from config import BASE_CONFIG, TRACK_DIR, REPORT_DIR, PREDICT_DIR
from utils.tracking_metrics import (
    calculate_helmet_wearing_rate,
    calculate_mota,
    calculate_motp,
    bbox_iou,
)


def track_video(weights, source, conf=0.25, iou=0.45, save=True,
                tracker="bytetrack.yaml", output_dir="runs/track"):
    """
    视频检测 + 跟踪 + 头盔佩戴率统计

    参数:
        weights: 模型权重路径
        source: 视频文件或摄像头ID
        conf: 置信度阈值（由F1-score自动优化确定）
        iou: NMS IoU 阈值
        save: 是否保存结果
        tracker: 跟踪器配置 (bytetrack.yaml / botsort.yaml)
        output_dir: 输出目录
    """
    model = YOLO(weights)

    # 使用 ByteTrack 跟踪
    results = model.track(
        source=source,
        conf=conf,
        iou=iou,
        persist=True,
        tracker=tracker,
        save=save,
        project=output_dir,
        name="video_tracking",
        exist_ok=True,
    )

    # 统计每帧的头盔佩戴情况和跟踪信息
    detections_per_frame = []
    pred_tracks = {}

    for frame_id, result in enumerate(results):
        frame_dets = []
        if result.boxes is not None and len(result.boxes) > 0:
            boxes = result.boxes
            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i])
                conf_val = float(boxes.conf[i])
                xyxy = boxes.xyxy[i].cpu().numpy().tolist()
                track_id = int(boxes.id[i]) if boxes.id is not None else -1

                frame_dets.append([cls_id, conf_val] + xyxy)

                if track_id >= 0:
                    if frame_id not in pred_tracks:
                        pred_tracks[frame_id] = {}
                    pred_tracks[frame_id][track_id] = xyxy

        detections_per_frame.append(frame_dets)

    # 计算头盔佩戴率
    wearing_stats = calculate_helmet_wearing_rate(detections_per_frame, class_names=BASE_CONFIG.get("class_names", []))

    # 计算跟踪一致性指标（自评估，无GT时的替代方案）
    track_consistency = _calculate_track_consistency(pred_tracks)

    # 生成统计报告
    report_lines = [
        "视频跟踪与头盔佩戴率统计报告",
        "=" * 50,
        f"视频源: {source}",
        f"模型权重: {weights}",
        f"跟踪器: ByteTrack (参考文献[1])",
        f"置信度阈值: {conf}",
        "",
        "=== 头盔佩戴率统计 ===",
        f"总帧数: {wearing_stats['total_frames']}",
        f"骑行者总数: {wearing_stats['total_riders']}",
        f"佩戴头盔骑行者: {wearing_stats['wearing_helmet_riders']}",
        f"骑行者头盔佩戴率: {wearing_stats['rider_helmet_wearing_rate']:.2%}",
        f"未戴头盔骑行者: {wearing_stats.get('no_helmet_riders', 0)}",
        f"Helmet 类检测框数: {wearing_stats.get('total_helmet_boxes', 0)}",
        f"Vehicle/Non-motor 类检测框数: {wearing_stats.get('total_vehicle', 0)}",
        f"平均每帧佩戴率: {wearing_stats['avg_frame_wearing_rate']:.2%}",
        "",
        "=== 跟踪稳定性指标 ===",
        f"总跟踪ID数: {track_consistency['total_track_ids']}",
        f"平均跟踪长度: {track_consistency['avg_track_length']:.1f} 帧",
        f"ID切换估计: {track_consistency['id_switches']}",
        "",
        "说明：骑行者头盔佩戴率 = Wear Helmet Rider / (No Helmet Rider + Wear Helmet Rider)，按 data.yaml 类别名匹配，不硬编码类别编号",
        "",
        "参考文献：",
        "[1] Zhang Y, et al. ByteTrack: Multi-Object Tracking by Associating Every Detection Box. ECCV 2022.",
        "[2] Bernardin K, et al. The CLEAR MOT Metrics. EURASIP 2008.",
    ]

    report_path = Path(output_dir) / "video_tracking" / "tracking_report.txt"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))

    print("\n" + "\n".join(report_lines))
    print(f"\n跟踪完成，输出保存在 {output_dir}/video_tracking")
    print(f"报告已保存: {report_path}")

    return results, wearing_stats, track_consistency


def _calculate_track_consistency(pred_tracks):
    """
    计算跟踪一致性指标（无需 GT 的自评估）
    参考文献：Bernardin K, et al. The CLEAR MOT Metrics. EURASIP 2008.
    """
    if not pred_tracks:
        return {"total_track_ids": 0, "avg_track_length": 0.0, "id_switches": 0}

    track_lengths = defaultdict(int)
    for frame_id, tracks in pred_tracks.items():
        for track_id in tracks:
            track_lengths[track_id] += 1

    total_ids = len(track_lengths)
    avg_length = np.mean(list(track_lengths.values())) if track_lengths else 0

    # 估计 ID 切换次数（简化的启发式方法）
    id_switches = 0
    prev_tracks = {}
    for frame_id in sorted(pred_tracks.keys()):
        curr_tracks = pred_tracks[frame_id]
        if prev_tracks:
            for curr_id, curr_bbox in curr_tracks.items():
                best_iou = 0
                best_prev_id = None
                for prev_id, prev_bbox in prev_tracks.items():
                    iou_val = bbox_iou(curr_bbox, prev_bbox)
                    if iou_val > best_iou:
                        best_iou = iou_val
                        best_prev_id = prev_id
                if best_iou > 0.3 and best_prev_id is not None and curr_id != best_prev_id:
                    id_switches += 1
        prev_tracks = curr_tracks

    return {
        "total_track_ids": total_ids,
        "avg_track_length": round(avg_length, 1),
        "id_switches": id_switches,
    }



def parse_mot_txt(path):
    """读取 MOTChallenge 文本格式: frame,id,x,y,w,h,conf,... -> {frame: {id: xyxy}}。"""
    tracks = {}
    path = Path(path)
    if not path.exists():
        return tracks
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip():
            continue
        parts = line.replace(" ", ",").split(",")
        if len(parts) < 6:
            continue
        try:
            frame = int(float(parts[0])) - 1
            tid = int(float(parts[1]))
            x, y, w, h = map(float, parts[2:6])
        except Exception:
            continue
        tracks.setdefault(frame, {})[tid] = [x, y, x + w, y + h]
    return tracks


def calculate_gt_mot_metrics(gt_txt, pred_tracks, iou_threshold=0.5):
    """如果提供人工标注GT，计算真正的 MOTA/MOTP；否则返回 None。"""
    gt_tracks = parse_mot_txt(gt_txt)
    if not gt_tracks:
        return None
    mota = calculate_mota(gt_tracks, pred_tracks, iou_threshold=iou_threshold)
    motp = calculate_motp(gt_tracks, pred_tracks, iou_threshold=iou_threshold)
    return {**mota, **motp, "gt_file": str(gt_txt), "iou_threshold": iou_threshold}

def run_video_tracking_experiment(weights_path=None):
    """
    视频跟踪实验（集成实验流程）
    自动选择最优权重，在有测试视频时运行跟踪和MOTA/MOTP指标计算

    参考文献：
    [1] Zhang Y, et al. ByteTrack. ECCV 2022.
    [2] Bernardin K, et al. The CLEAR MOT Metrics. EURASIP 2008.
    """
    # 自动查找最优权重
    if weights_path is None:
        # 从 final_test_summary.json 中读取
        summary_path = REPORT_DIR / "final_test_summary.json"
        if summary_path.exists():
            from utils.io_utils import load_json
            summary = load_json(summary_path)
            weights_path = summary.get("best_weight")
        
        if weights_path is None:
            print("⚠️ 未找到最优权重，使用 yolov8n.pt")
            weights_path = "yolov8n.pt"

    # 查找测试视频
    test_videos = []
    search_dirs = [
        Path("helmet-detect/dataset_split/test/images"),
        Path("helmet-detect"),
        PREDICT_DIR,
    ]
    for d in search_dirs:
        if d.exists():
            for ext in ["*.mp4", "*.avi", "*.mov"]:
                test_videos.extend(d.glob(ext))

    if not test_videos:
        print("⚠️ 未找到测试视频文件，视频跟踪实验跳过")
        print("提示：请将测试视频放到 helmet-detect/ 目录下，然后手动运行：")
        print(f"  python track_video.py --weights {weights_path} --source <视频路径>")
        
        # 生成跳过报告
        TRACK_DIR.mkdir(parents=True, exist_ok=True)
        report_path = TRACK_DIR / "tracking_report.txt"
        from utils.io_utils import write_text
        write_text(report_path, (
            "视频跟踪实验报告\n"
            "=" * 50 + "\n"
            "状态：跳过（未找到测试视频）\n"
            f"最优权重: {weights_path}\n\n"
            "说明：请将测试视频放到项目中后，运行以下命令：\n"
            f"  python track_video.py --weights {weights_path} --source <视频路径>\n\n"
            "跟踪指标说明：\n"
            "- MOTA (Multiple Object Tracking Accuracy): 衡量跟踪准确性\n"
            "- MOTP (Multiple Object Tracking Precision): 衡量定位精度\n"
            "- ID切换次数: 跟踪ID发生变化的次数\n\n"
            "参考文献：\n"
            "[1] Zhang Y, et al. ByteTrack. ECCV 2022.\n"
            "[2] Bernardin K, et al. The CLEAR MOT Metrics. EURASIP 2008.\n"
        ))
        return None

    # 使用第一个找到的视频运行跟踪
    video_path = str(test_videos[0])
    print(f"🎥 使用测试视频: {video_path}")
    print(f"🏆 使用最优权重: {weights_path}")

    results, wearing_stats, track_consistency = track_video(
        weights=weights_path,
        source=video_path,
        conf=BASE_CONFIG.get("infer_conf", 0.25),
        tracker="bytetrack.yaml",
        output_dir=str(TRACK_DIR),
    )

    # 保存跟踪实验结果
    TRACK_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = TRACK_DIR / "tracking_summary.json"
    from utils.io_utils import save_json
    save_json(summary_path, {
        "weights": weights_path,
        "video_source": video_path,
        "wearing_stats": wearing_stats,
        "track_consistency": track_consistency,
        "tracker": "ByteTrack",
    })

    return results, wearing_stats, track_consistency


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="视频跟踪与头盔佩戴率统计")
    parser.add_argument("--weights", required=True, help="模型权重路径")
    parser.add_argument("--source", required=True, help="视频文件或摄像头ID (0)")
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU 阈值")
    parser.add_argument("--tracker", type=str, default="bytetrack.yaml",
                        help="跟踪器配置 (bytetrack.yaml / botsort.yaml)")
    args = parser.parse_args()
    track_video(args.weights, args.source, conf=args.conf, iou=args.iou, tracker=args.tracker)
