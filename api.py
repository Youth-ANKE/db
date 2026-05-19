#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FastAPI 推理服务：图片检测 + 健康检查。"""

from __future__ import annotations

import base64
from functools import lru_cache
from typing import List, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from ultralytics import YOLO

from config import BASE_CONFIG
from utils.model_selection import default_model_weight, select_best_weight


@lru_cache(maxsize=1)
def get_model():
    weight = default_model_weight()
    model = YOLO(str(weight))
    return model, str(weight)


app = FastAPI(
    title="非机动车头盔检测 API",
    description="基于 YOLO 的头盔检测服务，支持图片上传检测。",
    version="3.0.0",
)


class DetectResponse(BaseModel):
    success: bool
    message: str
    detections: List[dict] = []
    image_width: Optional[int] = None
    image_height: Optional[int] = None
    wearing_rate: Optional[float] = None
    total_riders: Optional[int] = None
    model_path: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    model_path: str
    selected_variant: Optional[str] = None
    device: str


def _wearing_rate(detections: list[dict]) -> tuple[int, float]:
    no_helmet = sum(1 for d in detections if d.get("class_name") == "No Helmet Rider")
    wearing = sum(1 for d in detections if d.get("class_name") == "Wear Helmet Rider")
    total = no_helmet + wearing
    return total, wearing / max(total, 1)


@app.get("/", response_model=HealthResponse)
@app.get("/health", response_model=HealthResponse)
async def health_check():
    _, weight = get_model()
    selected = select_best_weight(require_exists=True)
    return {
        "status": "healthy",
        "model_path": weight,
        "selected_variant": selected.get("variant"),
        "device": str(BASE_CONFIG["device"]),
    }


@app.post("/detect", response_model=DetectResponse)
async def detect(
    file: UploadFile = File(..., description="待检测的图片文件"),
    conf: float = BASE_CONFIG["infer_conf"],
    iou: float = BASE_CONFIG["infer_iou"],
    imgsz: int = BASE_CONFIG["imgsz"],
):
    if not (file.content_type or "").startswith("image/"):
        raise HTTPException(400, "文件类型必须是图片")
    try:
        contents = await file.read()
        img = cv2.imdecode(np.frombuffer(contents, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(400, "无法解码图片")

        model, weight = get_model()
        result = model(img, conf=conf, iou=iou, imgsz=imgsz, device=BASE_CONFIG["device"])[0]
        detections = []
        if result.boxes is not None:
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                cls_id = int(box.cls[0])
                detections.append({
                    "bbox": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                    "confidence": round(float(box.conf[0]), 4),
                    "class_id": cls_id,
                    "class_name": result.names.get(cls_id, str(cls_id)) if isinstance(result.names, dict) else result.names[cls_id],
                })
        total_riders, wearing_rate = _wearing_rate(detections)
        return {
            "success": True,
            "message": f"检测到 {len(detections)} 个目标",
            "detections": detections,
            "image_width": img.shape[1],
            "image_height": img.shape[0],
            "wearing_rate": round(wearing_rate, 4),
            "total_riders": total_riders,
            "model_path": weight,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"检测失败: {e}")


@app.post("/detect_base64")
async def detect_base64(image_base64: str, conf: float = BASE_CONFIG["infer_conf"], iou: float = BASE_CONFIG["infer_iou"], imgsz: int = BASE_CONFIG["imgsz"]):
    try:
        img = cv2.imdecode(np.frombuffer(base64.b64decode(image_base64), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(400, "无法解码图片")
        model, _ = get_model()
        result_img = model(img, conf=conf, iou=iou, imgsz=imgsz, device=BASE_CONFIG["device"])[0].plot()
        _, buffer = cv2.imencode(".jpg", result_img)
        return JSONResponse(content={"success": True, "result_image_base64": base64.b64encode(buffer).decode("utf-8")})
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"检测失败: {e}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
