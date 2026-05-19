#!/usr/bin/env python3
"""
打包脚本 - 将整个项目打包为压缩文件
"""

import os
import shutil
import tarfile
from pathlib import Path
from datetime import datetime

def get_project_root():
    return Path(__file__).resolve().parent

def create_package():
    root = get_project_root()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 打包文件名
    package_name = f"yolo_detection_project_{timestamp}"
    
    # 需要打包的目录和文件
    include_patterns = [
        "*.py",
        "*.yaml",
        "*.yml",
        "*.sh",
        "*.txt",
        "*.md",
        "Dockerfile",
        "models/",
        "utils/",
        "ui/",
        "tests/",
        "docs/",
        "tools/",
    ]
    
    # 需要排除的目录
    exclude_dirs = {
        "__pycache__",
        ".git",
        ".idea",
        ".venv",
        "venv",
        "env",
        "node_modules",
        "runs",
        "experiment_results",
        "checkpoints",
        "datasets",
        ".pytest_cache",
        "__pypackages__",
        "*.egg-info",
        ".mypy_cache",
        ".ruff_cache",
        "dist",
        "build",
    }
    
    # 创建打包目录
    package_dir = root / package_name
    package_dir.mkdir(exist_ok=True)
    
    # 复制文件
    def should_include(path):
        path_str = str(path)
        for exclude in exclude_dirs:
            if exclude in path_str:
                return False
        return True
    
    # 复制源代码
    for pattern in include_patterns:
        if "/" in pattern:
            # 目录
            dir_name = pattern.rstrip("/*")
            src_dir = root / dir_name
            if src_dir.exists():
                dst_dir = package_dir / dir_name
                dst_dir.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(src_dir, dst_dir, dirs_exist_ok=True)
        else:
            # 文件
            for f in root.glob(pattern):
                if should_include(f) and f.is_file():
                    dst = package_dir / f.name
                    shutil.copy2(f, dst)
    
    # 复制必要的隐藏文件
    for hidden in [".gitignore"]:
        src = root / hidden
        if src.exists():
            shutil.copy2(src, package_dir / hidden)
    
    # 创建压缩包
    tar_name = f"{package_name}.tar.gz"
    tar_path = root / tar_name
    
    print(f"正在创建压缩包: {tar_name}")
    with tarfile.open(tar_path, "w:gz") as tar:
        tar.add(package_dir, arcname=package_name)
    
    # 清理临时目录
    shutil.rmtree(package_dir)
    
    print(f"✅ 打包完成: {tar_path}")
    print(f"📦 大小: {tar_path.stat().st_size / 1024 / 1024:.2f} MB")
    
    return tar_path

if __name__ == "__main__":
    create_package()
