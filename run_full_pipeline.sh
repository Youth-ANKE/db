#!/bin/bash
set -e

# 1. 运行核心实验
bash run_all.sh

# 2. 导出最佳模型为 ONNX 和 TensorRT
echo "导出最佳模型..."
python export_model.py

# 3. 运行 API 服务（可选，后台运行）
# echo "启动 API 服务..."
# nohup python api.py > api.log 2>&1 &

echo "完整流水线执行完毕！"