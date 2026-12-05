# 实验结果目录

本目录存放 MoECLIP 修改版（`MoECLIP-dual-moe`）各版本实验的原始日志与逐 epoch 结果。

- 论文：**MoECLIP: Patch-Specialized Experts for Zero-shot Anomaly Detection**（CVPR 2026）
- 基线代码：[CoCoRessa/MoECLIP](https://github.com/CoCoRessa/MoECLIP)

## 目录结构（统一格式）

每个已完成实验的版本目录 `v*/` 统一包含两类文件：

```
v*/
├── logs/        # 原始完整测试日志（.log，最详尽的证据）
└── per_epoch/   # 逐 epoch 结构化结果（.json，与 logs 一一对应）
```

`per_epoch/*.json` 为标准 JSON 数组，每项字段为：

```json
{ "epoch": 1, "pixel_AUROC": 90.28, "pixel_AP": 39.77, "image_AUROC": 87.96, "image_AP": 94.78 }
```

文件名与 `logs/` 中的日志一一对应（去 `.log` 后缀）。

## 版本索引

| 版本 | 说明 | 训练集 | epoch 数 | 测试数据集数 |
|---|---|---|---|---|
| v1 | 双侧 MoE（文本侧引入独立 MoE） | VisA（VisA 行用 MVTec 权重） | 20 | 14 |
| v2 | 视觉引导的文本路由（已证有害，默认关） | VisA | 20 | 4 |
| v3 | 状态感知双专家池 | VisA | 20 | 14 |
| v4 | v1 热启动 + 仅训异常池 + 文本锚点损失 | VisA | 5 | 6 |
| v5 | 共享文本 MoE + 可学习层残差门 | VisA | 20 | 6 |
| v6 / v6_detach | 文本引导视觉路由（V6-A / V6-B，**待跑**） | VisA | 20 | 计划 5 |

## 指标口径

- 指标顺序：**pixel AUROC / pixel AP / image AUROC / image AP**（与 per_epoch 字段一致）。
- 训练→测试方向：默认 VisA 权重测试其余数据集；v1 的 `VisA` 一行用 MVTec 权重测试（与论文一致）。
- 无效值说明：`Head CT` 无像素标注 → pixel 两列为空；结肠息肉五集（ColonDB/ClinicDB/CVC-300/Endo/Kvasir）为单类别、无正常样本 → image 两列为 0（与论文口径一致）。

> 各版本的改动说明见仓库根目录的 `修改总结.md`。
