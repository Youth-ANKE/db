import pytest
from utils.metrics import get_metric_from_val, ensure_float, calculate_f1_curve, plot_bar_comparison
from utils.tracking_metrics import calculate_helmet_wearing_rate, calculate_mota, bbox_iou
import pandas as pd
from pathlib import Path
import tempfile


class MockValResults:
    class box:
        map50 = 0.7
        map = 0.5
        mp = 0.8
        mr = 0.6
        ap = [0.5, 0.6, 0.7, 0.4]
        ap50 = [0.7, 0.8, 0.9, 0.6]


class MockValResultsEmpty:
    class box:
        map50 = 0.0
        map = 0.0
        mp = 0.0
        mr = 0.0
        ap = []
        ap50 = []


def test_get_metric_from_val():
    mock = MockValResults()
    metrics = get_metric_from_val(mock)
    assert metrics["mAP50"] == 0.7
    assert metrics["mAP50_95"] == 0.5
    assert metrics["precision"] == 0.8
    assert metrics["recall"] == 0.6


def test_get_metric_from_val_empty():
    mock = MockValResultsEmpty()
    metrics = get_metric_from_val(mock)
    assert metrics["mAP50"] == 0.0
    assert metrics["mAP50_95"] == 0.0


def test_ensure_float():
    assert ensure_float(0.5) == 0.5
    assert ensure_float("0.3") == 0.3
    assert ensure_float("invalid", 1.0) == 1.0


def test_bbox_iou():
    box1 = [0, 0, 10, 10]
    box2 = [5, 5, 15, 15]
    iou = bbox_iou(box1, box2)
    assert 0 < iou < 1  # 部分重叠
    
    box3 = [0, 0, 10, 10]
    box4 = [0, 0, 10, 10]
    iou_same = bbox_iou(box3, box4)
    assert abs(iou_same - 1.0) < 1e-6


def test_calculate_helmet_wearing_rate():
    # 测试数据：每帧的检测结果 [class_id, conf, x1, y1, x2, y2]
    detections = [
        [[2, 0.9, 10, 10, 50, 50], [1, 0.8, 60, 10, 100, 50]],  # 1 wearing, 1 no helmet
        [[2, 0.85, 10, 10, 50, 50], [2, 0.9, 60, 10, 100, 50]],  # 2 wearing
    ]
    result = calculate_helmet_wearing_rate(detections)
    assert result["total_riders"] == 4
    assert result["wearing_helmet_riders"] == 3
    assert abs(result["rider_helmet_wearing_rate"] - 3/4) < 0.01


def test_plot_bar_comparison():
    df = pd.DataFrame({
        "variant": ["baseline", "augmented", "se"],
        "mAP50_95": [0.45, 0.52, 0.55],
    })
    with tempfile.TemporaryDirectory() as tmpdir:
        save_path = Path(tmpdir) / "test_plot.png"
        plot_bar_comparison(df, "variant", "mAP50_95", save_path, "Test")
        assert save_path.exists()
