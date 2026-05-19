#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""数据集审计脚本：统计划分、类别分布、空标签、疑似越界标签。"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from config import BASE_CONFIG, REPORT_DIR
from utils.io_utils import write_text

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _resolve(p: str, root: Path) -> Path:
    path = Path(p)
    return path if path.is_absolute() else (root / path).resolve()


def audit_dataset(data_yaml: str | None = None) -> dict:
    yaml_path = Path(data_yaml or BASE_CONFIG["data"]).resolve()
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    root = _resolve(str(cfg.get("path", yaml_path.parent)), yaml_path.parent)
    names = cfg["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=lambda x: int(x))]
    nc = int(cfg["nc"])

    report = {"yaml": str(yaml_path), "root": str(root), "nc": nc, "names": names, "splits": {}}
    lines = ["数据集审计报告", "=" * 30, f"YAML: {yaml_path}", f"Root: {root}", f"Classes({nc}): {names}", ""]

    for split in ["train", "val", "test"]:
        if split not in cfg:
            continue
        image_dir = _resolve(str(cfg[split]), root)
        label_dir = Path(str(image_dir).replace("/images", "/labels"))
        images = [p for p in image_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS] if image_dir.exists() else []
        counts = Counter()
        empty_labels = 0
        missing_labels = 0
        bad_labels = []
        bbox_area_sum = defaultdict(float)

        for img in images:
            label = label_dir / f"{img.stem}.txt"
            if not label.exists():
                missing_labels += 1
                continue
            txt = label.read_text(encoding="utf-8", errors="ignore").strip()
            if not txt:
                empty_labels += 1
                continue
            for line_no, line in enumerate(txt.splitlines(), 1):
                parts = line.split()
                if len(parts) < 5:
                    bad_labels.append(f"{label}:{line_no}: 字段不足")
                    continue
                try:
                    cls = int(float(parts[0])); x, y, w, h = map(float, parts[1:5])
                except Exception:
                    bad_labels.append(f"{label}:{line_no}: 无法解析")
                    continue
                if cls < 0 or cls >= nc or not all(0 <= v <= 1 for v in [x, y, w, h]) or w <= 0 or h <= 0:
                    bad_labels.append(f"{label}:{line_no}: 越界 cls={cls}, bbox={[x,y,w,h]}")
                    continue
                counts[cls] += 1
                bbox_area_sum[cls] += w * h

        split_report = {
            "image_dir": str(image_dir),
            "label_dir": str(label_dir),
            "images": len(images),
            "missing_labels": missing_labels,
            "empty_labels": empty_labels,
            "class_counts": {names[k] if k < len(names) else str(k): v for k, v in sorted(counts.items())},
            "bad_labels_sample": bad_labels[:20],
        }
        report["splits"][split] = split_report
        lines += [f"[{split}]", f"images: {len(images)}", f"missing_labels: {missing_labels}", f"empty_labels: {empty_labels}", "class_counts:"]
        for i in range(nc):
            cname = names[i] if i < len(names) else f"class_{i}"
            avg_area = bbox_area_sum[i] / counts[i] if counts[i] else 0.0
            lines.append(f"  - {i} {cname}: {counts[i]} boxes, avg normalized area={avg_area:.5f}")
        if bad_labels:
            lines.append("bad_labels_sample:")
            lines += [f"  - {x}" for x in bad_labels[:20]]
        lines.append("")

    out = REPORT_DIR / "dataset_audit_report.txt"
    write_text(out, "\n".join(lines))
    print("\n".join(lines))
    print(f"✅ 数据集审计报告已保存: {out}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=None, help="数据集 YAML 路径")
    args = parser.parse_args()
    audit_dataset(args.data)
