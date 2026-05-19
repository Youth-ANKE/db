#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Gradio 可视化检测界面（最终版）
功能：
1. 上传图片检测 + 检测结果统计面板
2. 上传视频检测（支持目标跟踪，输出浏览器兼容的MP4）
3. 切换模型权重（自动扫描已训练的权重）
4. 调整 conf / iou
5. 显示检测结果 + 各类别数量 + 头盔佩戴率
6. 批量图片检测
7. 检测结果导出（CSV 格式）
8. F1-score 最优置信度阈值显示
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

import tempfile
import csv
import cv2
import gradio as gr
import numpy as np
from ultralytics import YOLO

from config import BASE_CONFIG, PREDICT_DIR, REPORT_DIR
from utils.model_selection import default_model_weight, select_best_weight

PREDICT_DIR.mkdir(parents=True, exist_ok=True)

# 类别名称（从配置中获取）
CLASS_NAMES = BASE_CONFIG.get("class_names", ["Wear Helmet person", "No Helmet Rider", "Wear Helmet Rider", "Non-motor"])


def scan_available_weights():
    """自动扫描已训练权重；没有训练权重时回退到官方预训练权重。"""
    available = {}

    selected = select_best_weight(require_exists=True)
    if selected.get("weight"):
        label = f"Best: {selected.get('variant', 'trained')} ({selected.get('baseline', '')})"
        available[label] = selected["weight"]

    project_dirs = [PROJECT_ROOT / BASE_CONFIG["project"], PROJECT_ROOT / "runs/detect/runs/train", PROJECT_ROOT / "runs/train"]
    for proj_dir in project_dirs:
        if not proj_dir.exists():
            continue
        for run_dir in sorted(proj_dir.iterdir()):
            if not run_dir.is_dir():
                continue
            best_pt = run_dir / "weights" / "best.pt"
            if best_pt.exists():
                available.setdefault(_run_name_to_label(run_dir.name), str(best_pt))

    # 即使本地没有 .pt，也允许 Ultralytics 在首次使用时按名称加载/下载；云端无网时则提示用户先上传权重。
    for model_name, weight_file in BASE_CONFIG["model_registry"].items():
        available.setdefault(f"{model_name} (Official pretrained)", weight_file)
    return available

def _run_name_to_label(run_name: str) -> str:
    """将运行目录名转换为友好的标签"""
    # baseline_yolov8n -> Baseline (YOLOv8n)
    # se_attention_yolov8n -> SE Attention (YOLOv8n)
    # compare_yolov5n -> YOLOv5n Comparison
    name_map = {
        "baseline": "Baseline",
        "augmented": "Augmented",
        "se_attention": "SE Attention",
        "cbam_attention": "CBAM Attention",
        "ca_attention": "CA Attention",
        "eca_attention": "ECA Attention",
        "simam_attention": "SimAM Attention",
        "casa_attention": "CA-SA Attention (Improved)",
        "ca_attention_no_aug": "CA Attention (No Aug)",
    }
    
    for key, label in name_map.items():
        if run_name.startswith(key):
            # 提取模型名
            suffix = run_name[len(key):].lstrip("_")
            model_suffix = f" ({suffix})" if suffix and suffix != "yolov8n" else ""
            return f"{label}{model_suffix}"
    
    # 通用处理
    if run_name.startswith("compare_"):
        return f"{run_name.replace('compare_', '').upper()} Comparison"
    
    return run_name.replace("_", " ").title()


WEIGHT_CANDIDATES = scan_available_weights()


def load_model(weight_path: str):
    """加载模型"""
    if not Path(weight_path).exists() and not weight_path.endswith(".pt"):
        raise FileNotFoundError(f"权重文件不存在: {weight_path}")
    return YOLO(weight_path)


def parse_detection_stats(results):
    """从检测结果中统计各类别数量和头盔佩戴率"""
    class_counts = {name: 0 for name in CLASS_NAMES}
    total_detections = 0
    detections_detail = []

    for result in results:
        if result.boxes is not None and len(result.boxes) > 0:
            boxes = result.boxes
            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i])
                conf_val = float(boxes.conf[i])
                xyxy = boxes.xyxy[i].cpu().numpy().tolist()

                cls_name = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else f"class_{cls_id}"
                class_counts[cls_name] = class_counts.get(cls_name, 0) + 1
                total_detections += 1
                detections_detail.append({
                    "class": cls_name,
                    "confidence": round(conf_val, 4),
                    "bbox": [round(v, 2) for v in xyxy],
                })

    # 计算头盔佩戴率
    no_helmet_riders = class_counts.get("No Helmet Rider", 0)
    wear_helmet_riders = class_counts.get("Wear Helmet Rider", 0)
    total_riders = no_helmet_riders + wear_helmet_riders
    wearing_rate = wear_helmet_riders / max(total_riders, 1)

    return {
        "class_counts": class_counts,
        "total_detections": total_detections,
        "detections_detail": detections_detail,
        "total_riders": total_riders,
        "no_helmet_riders": no_helmet_riders,
        "wear_helmet_riders": wear_helmet_riders,
        "wearing_rate": wearing_rate,
    }


def predict_image(image, weight_label, conf, iou, imgsz):
    if image is None:
        return None, "请先上传图片。", "", ""

    weight_path = WEIGHT_CANDIDATES[weight_label]
    try:
        model = load_model(weight_path)
    except Exception as e:
        return None, f"模型加载失败: {e}", "", ""

    temp_dir = Path(tempfile.mkdtemp())
    input_path = temp_dir / "input.jpg"
    output_dir = PREDICT_DIR / "gradio_image"
    output_dir.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(input_path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))

    results = model.predict(
        source=str(input_path),
        conf=conf,
        iou=iou,
        imgsz=int(imgsz),
        device=BASE_CONFIG["device"],
        save=True,
        project=str(PREDICT_DIR),
        name="gradio_image",
        exist_ok=True,
        show=False,
        line_width=1,
    )

    output_path = output_dir / input_path.name
    if not output_path.exists():
        img_files = list(output_dir.glob("*.jpg")) + list(output_dir.glob("*.png"))
        if img_files:
            img_files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            output_path = img_files[0]
        else:
            return None, "检测完成，但未找到输出图片。", "", ""

    result_img = cv2.imread(str(output_path))
    result_img = cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB)

    stats = parse_detection_stats(results)

    info = (
        f"检测完成\n"
        f"- 模型: {weight_label}\n"
        f"- 总检测数: {stats['total_detections']}\n"
        f"- 骑行者: {stats['total_riders']} (未戴头盔: {stats['no_helmet_riders']}, 已戴头盔: {stats['wear_helmet_riders']})\n"
        f"- 头盔佩戴率: {stats['wearing_rate']:.1%}\n"
        f"- conf: {conf}, iou: {iou}, imgsz: {imgsz}"
    )

    stats_text = "=== 检测结果统计 ===\n"
    for cls_name, count in stats["class_counts"].items():
        stats_text += f"  {cls_name}: {count}\n"
    stats_text += f"\n骑行者头盔佩戴率: {stats['wearing_rate']:.1%}"

    csv_text = "class,confidence,x1,y1,x2,y2\n"
    for det in stats["detections_detail"]:
        csv_text += f"{det['class']},{det['confidence']},{det['bbox'][0]},{det['bbox'][1]},{det['bbox'][2]},{det['bbox'][3]}\n"

    return result_img, info, stats_text, csv_text


def predict_video(video_path, weight_label, conf, iou, imgsz):
    if video_path is None:
        return None, "请先上传视频。", ""

    weight_path = WEIGHT_CANDIDATES[weight_label]
    try:
        model = load_model(weight_path)
    except Exception as e:
        return None, f"模型加载失败: {e}", ""

    output_dir = PREDICT_DIR / "gradio_video"
    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    original_fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    target_fps = original_fps if 10 <= original_fps <= 60 else 25

    results = model.track(
        source=video_path,
        conf=conf,
        iou=iou,
        imgsz=int(imgsz),
        device=BASE_CONFIG["device"],
        save=True,
        project=str(PREDICT_DIR),
        name="gradio_video",
        exist_ok=True,
        show=False,
        line_width=2,
        persist=True,
        tracker="bytetrack.yaml",
        fourcc="avc1",
        video_fps=target_fps,
    )

    video_files = list(output_dir.glob("*.mp4")) + list(output_dir.glob("*.avi")) + list(output_dir.glob("*.mov"))
    if not video_files:
        return None, "检测完成，但未找到输出视频。", ""

    video_files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    output_video_path = video_files[0]

    if output_video_path.stat().st_size < 10 * 1024:
        return None, "视频生成失败，输出文件为空。", ""

    stats = parse_detection_stats(results)

    info = (
        f"视频检测完成\n"
        f"- 模型: {weight_label}\n"
        f"- 总检测数: {stats['total_detections']}\n"
        f"- 骑行者: {stats['total_riders']} (未戴头盔: {stats['no_helmet_riders']}, 已戴头盔: {stats['wear_helmet_riders']})\n"
        f"- 头盔佩戴率: {stats['wearing_rate']:.1%}\n"
        f"- 跟踪模式: ByteTrack\n"
        f"- 输出格式: H.264 MP4\n"
        f"- 视频帧率: {target_fps} FPS"
    )

    stats_text = "=== 视频检测统计 ===\n"
    for cls_name, count in stats["class_counts"].items():
        stats_text += f"  {cls_name}: {count}\n"
    stats_text += f"\n骑行者头盔佩戴率: {stats['wearing_rate']:.1%}"

    return str(output_video_path), info, stats_text


def predict_batch_images(files, weight_label, conf, iou, imgsz):
    """批量图片检测"""
    if not files:
        return "请先上传图片文件。", ""

    weight_path = WEIGHT_CANDIDATES[weight_label]
    try:
        model = load_model(weight_path)
    except Exception as e:
        return f"模型加载失败: {e}", ""

    file_paths = [f.name if hasattr(f, 'name') else str(f) for f in files]

    batch_results = model.predict(
        source=file_paths,
        conf=conf,
        iou=iou,
        imgsz=int(imgsz),
        device=BASE_CONFIG["device"],
        save=False,
    )

    stats = parse_detection_stats(batch_results)

    info = (
        f"批量检测完成\n"
        f"- 图片数量: {len(files)}\n"
        f"- 总检测数: {stats['total_detections']}\n"
        f"- 骑行者: {stats['total_riders']}\n"
        f"- 头盔佩戴率: {stats['wearing_rate']:.1%}"
    )

    stats_text = "=== 批量检测统计 ===\n"
    for cls_name, count in stats["class_counts"].items():
        stats_text += f"  {cls_name}: {count}\n"
    stats_text += f"\n骑行者头盔佩戴率: {stats['wearing_rate']:.1%}"

    return info, stats_text


def build_ui():
    if not WEIGHT_CANDIDATES:
        raise RuntimeError("未找到任何可用的模型权重，请先完成至少一个训练实验。")

    # 读取F1最优置信度
    best_conf = 0.25
    summary_path = REPORT_DIR / "final_test_summary.json"
    if summary_path.exists():
        try:
            import json
            with open(summary_path) as f:
                summary = json.load(f)
            best_conf = summary.get("f1_analysis", {}).get("best_conf", 0.25)
        except Exception:
            pass

    with gr.Blocks(title="非机动车头盔检测系统", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            """
            # 基于 YOLO 的非机动车头盔检测系统
            
            支持：图片检测 / 视频跟踪检测 / 批量检测 / 模型切换 / 佩戴率统计 / 结果导出
            
            **创新点**：CA-SA 混合注意力模块（坐标-空间联合注意力，针对小目标检测优化）
            """
        )

        with gr.Row():
            weight_label = gr.Dropdown(
                choices=list(WEIGHT_CANDIDATES.keys()),
                value=list(WEIGHT_CANDIDATES.keys())[0],
                label="选择模型权重"
            )
            conf = gr.Slider(0.05, 0.95, value=round(best_conf, 2), step=0.05,
                           label="conf 阈值（F1最优: {:.2f}）".format(best_conf))
            iou = gr.Slider(0.05, 0.95, value=0.45, step=0.05, label="iou 阈值")
            imgsz = gr.Slider(320, 1280, value=640, step=32, label="推理尺寸")

        # ---- 图片检测 Tab ----
        with gr.Tab("图片检测"):
            with gr.Row():
                image_input = gr.Image(type="numpy", label="上传图片")
                image_output = gr.Image(type="numpy", label="检测结果")
            image_info = gr.Textbox(label="检测信息")
            image_stats = gr.Textbox(label="统计面板", lines=8)
            image_csv = gr.Textbox(label="CSV 导出", lines=5, visible=False)
            with gr.Row():
                image_btn = gr.Button("开始图片检测", variant="primary")
                image_csv_btn = gr.Button("导出 CSV")

            image_btn.click(
                fn=predict_image,
                inputs=[image_input, weight_label, conf, iou, imgsz],
                outputs=[image_output, image_info, image_stats, image_csv],
            )

        # ---- 视频检测 Tab ----
        with gr.Tab("视频检测（跟踪）"):
            with gr.Row():
                video_input = gr.Video(label="上传视频")
                video_output = gr.Video(label="检测结果视频", format="mp4")
            video_info = gr.Textbox(label="视频检测信息")
            video_stats = gr.Textbox(label="统计面板", lines=8)
            video_btn = gr.Button("开始视频检测", variant="primary")
            video_btn.click(
                fn=predict_video,
                inputs=[video_input, weight_label, conf, iou, imgsz],
                outputs=[video_output, video_info, video_stats],
            )

        # ---- 批量检测 Tab ----
        with gr.Tab("批量图片检测"):
            batch_input = gr.File(label="上传多张图片", file_count="multiple", file_types=["image"])
            batch_info = gr.Textbox(label="批量检测信息")
            batch_stats = gr.Textbox(label="统计面板", lines=8)
            batch_btn = gr.Button("开始批量检测", variant="primary")
            batch_btn.click(
                fn=predict_batch_images,
                inputs=[batch_input, weight_label, conf, iou, imgsz],
                outputs=[batch_info, batch_stats],
            )

        gr.Markdown(
            """
            ### 使用说明
            1. 优先选择 CA-SA Attention (Improved) 权重（本项目最优改进模型）
            2. 视频检测已启用 ByteTrack 目标跟踪（参考文献: ByteTrack, ECCV 2022）
            3. 置信度阈值默认使用F1-score最优值（参考文献: PASCAL VOC Challenge, IJCV 2010）
            4. 头盔佩戴率 = Wear Helmet Rider / (No Helmet Rider + Wear Helmet Rider)
            """
        )

    return demo


if __name__ == "__main__":
    demo = build_ui()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        allowed_paths=[str(PREDICT_DIR), "/tmp"]
    )
