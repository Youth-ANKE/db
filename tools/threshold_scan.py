#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""按验证集 F1 扫描部署置信度阈值。"""

import argparse
import pandas as pd

from config import REPORT_DIR
from utils.model_selection import default_model_weight
from utils.thresholds import scan_conf_threshold
from utils.io_utils import save_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=None, help="权重路径，默认自动选择最优权重")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"], help="建议使用 val，不建议用 test 调参")
    args = parser.parse_args()

    weights = args.weights or default_model_weight()
    result = scan_conf_threshold(weights, split=args.split)
    save_json(REPORT_DIR / "threshold_scan.json", result)
    pd.DataFrame(result["curve"]).to_csv(REPORT_DIR / "threshold_scan_curve.csv", index=False)
    print(f"最佳 conf={result['best_conf']}, F1={result['best_f1']:.4f}, P={result['precision']:.4f}, R={result['recall']:.4f}")
    print(f"结果已保存: {REPORT_DIR / 'threshold_scan.json'}")


if __name__ == "__main__":
    main()
