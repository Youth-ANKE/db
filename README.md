# 非机动车头盔检测实验平台（YOLOv5n / YOLOv8n / YOLO11n）

本项目用于非机动车骑行者头盔检测，重点不是只训练一个模型，而是形成可复现、环环相扣的对比实验链路：

1. **模型对比**：YOLOv5n、YOLOv8n、YOLO11n 在同一数据集、同一训练配置、关闭增强条件下对比，自动选择最优基线。
2. **超参数调优**：基于最优基线搜索 batch、学习率、优化器、Mosaic/MixUp 参数，结果写入 `experiment_results/reports/best_hyperparams.json`。
3. **基线实验**：使用最优模型 + 最优超参数 + 关闭增强，作为唯一基准。
4. **增强实验**：在基线基础上开启最优增强配置。
5. **注意力实验**：在增强实验基础上对比 SE、CBAM、CA、ECA、SimAM、CA-SA。
6. **位置/组件消融**：比较注意力插入位置，并在完整消融中拆分“增强贡献”和“注意力贡献”。
7. **测试集评估**：验证集选模，测试集只做最终报告，输出 mAP50、mAP50-95、Precision、Recall、F1 建议阈值。
8. **视频跟踪与 UI**：UI 调用最优权重；视频检测使用 ByteTrack 缓解漏检和轨迹断裂。

## 目录结构

```text
.
├── main.py                       # 实验主入口
├── experiments.py                # 训练/验证/消融主流程
├── config.py                     # 全局配置
├── my-data.yaml                  # 数据集配置模板
├── models/attention.py           # SE/CBAM/CA/ECA/SimAM/CA-SA 注意力模块
├── models/factory.py             # 模型构建与注意力插入
├── utils/hparams.py              # 最优超参数读写
├── utils/model_selection.py      # 最优权重选择
├── utils/thresholds.py           # 阈值扫描工具
├── tools/dataset_audit.py        # 数据集审计
├── ui/app.py                     # Gradio UI
├── api.py                        # FastAPI 服务
└── docs/                         # 答辩与实验规范说明
```

## 云端快速开始（腾讯 CNB / H20）

> `start.sh` 保留 COS 数据同步逻辑，只做轻量提示增强。你的 COS 密钥仍建议通过环境变量传入。

```bash
bash start.sh
python main.py --run dataset_audit
bash run_all.sh
```

## 单独运行关键实验

```bash
# 1. 数据集审计
python main.py --run dataset_audit

# 2. 模型对比，自动选择最优基线
python main.py --run compare_models

# 3. 快速调参
python main.py --run batch_size_comparison --fast
python main.py --run lr_comparison --fast
python main.py --run optimizer_comparison --fast
python main.py --run aug_param_comparison --fast

# 4. 基线 / 增强 / 注意力
python main.py --run train_baseline
python main.py --run train_augmented
python main.py --run train_with_attention --attention ca
python main.py --run train_with_attention --attention casa

# 5. 消融与最终测试
python main.py --run ablation_experiment_full
python main.py --run test_best_model

# 6. UI 与 API
python ui/app.py
python api.py
```

## 论文/答辩建议指标

不要只写“conf 达到 0.6”。建议至少报告：

- mAP50、mAP50-95（主指标建议 mAP50-95）
- Precision、Recall、F1
- 每类 AP（Helmet / No Helmet Rider / Wear Helmet Rider / Vehicle）
- FPS、Latency、参数量、FLOPs、显存
- 混淆矩阵、PR 曲线、F1-Confidence 曲线
- 视频场景：ID switch、平均轨迹长度；有人工 GT 时报告 MOTA/MOTP/IDF1

## 创新点表述建议

中期答辩中“注意力机制不是自己开发的”容易被认为创新不足。优化后的项目保留已有 SE/CBAM/CA/ECA/SimAM 作为横向对比，并将 **CA-SA** 作为项目轻量改进点：

- CA 分支保留坐标方向感知，适合骑行者/头盔这类小目标定位；
- SA 分支增强局部空间响应，缓解遮挡、运动模糊下的漏检；
- 1×1 融合分支控制参数量，保证 YOLO-nano 系列轻量部署；
- 通过“CA-SA vs CA vs CBAM vs 无注意力”“插入位置”“无增强/有增强”消融验证，不只是轮流插拔。

## 注意

- 数据集未随代码打包，请运行 `start.sh` 从 COS 同步或手动放置到 `helmet-detect/dataset_split`。
- 最终论文中应避免用测试集调阈值；阈值应由验证集 F1/PR 曲线确定，测试集只报告最终指标。
- 如果要报告 MOTA/MOTP，需要准备视频帧级人工跟踪标注；没有 GT 时只能报告跟踪稳定性指标，不能宣称是真正的 MOTA/MOTP。
