# MoECLIP-dual-moe

基于 [MoECLIP](https://github.com/CoCoRessa/MoECLIP)（CVPR 2026）的**修改版**：在原论文"视觉侧 patch 级 MoE"的基础上，把**文本侧也升级为专家化**，并沿"双侧专家化 → 跨模态协同 → 更优归纳偏置"的主线做了 6 个版本的改动。

## 我做了什么（v1–v6 一览）

| 版本 | 改动 | 结果 |
|---|---|---|
| **v1** | 双侧 MoE（文本侧引入独立 MoE） | ✅ 优于复现 baseline，Pixel AP +1.68 |
| **v2** | 视觉引导的文本路由 | ❌ 工业集下降，默认关闭 |
| **v3** | 状态感知双专家池 | ⚠️ 混合：部分升、医学集降 |
| **v4** | v1 热启动 + 仅训异常池 + 锚点损失 | ❌ 整体退化 |
| **v5** | 共享文本 MoE + 可学习层残差门 | ⚠️ 略优于 v3、不及 v1 |
| **v6** | 文本引导的视觉路由（V6-A/B） | ⏳ 已实现，待实验 |

**当前已完成实验的最优版本仍是 v1。** v6 是下一步的“语义保持型双侧协同”实验，尚无结果。完整动机、配置、结果、复现命令见下方文档。

## 文档导航

| 想了解 | 看这份 | 位置 |
|---|---|---|
| **我的 6 个改动的全景**（动机/结构/结果/命令/横向对照） | [`修改总结.md`](./修改总结.md) | 本目录 |
| **论文原版说明 + 14 数据集下载链接 + ViT-L 权重链接** | [`README.md`](./MoECLIP-main/README.md) | `MoECLIP-main/` |
| **实验结果的格式与版本索引** | [`results/README.md`](./MoECLIP-main/results/README.md) | `MoECLIP-main/results/` |

## 快速开始

```bash
cd MoECLIP-main
conda create -n moeclip python=3.10.18 -y
conda activate moeclip
pip install -r requirements.txt
```

下载数据集与 OpenCLIP ViT-L-14-336px 权重（链接见 `MoECLIP-main/README.md`），并在 `dataset/constants.py` 中把 `BASE_PATH` 指向你的数据目录。

各版本的训练/测试命令见 [`修改总结.md`](./修改总结.md) 第十节，或直接用对应的 `run_v*_train_test.bat` 脚本（V6 使用 `run_v6_train_test.bat`，可选参数 `detach` 运行 V6-B）。

## 目录结构

```
MoECLIP-dual-moe/
├── README.md            ← 本文件（门面）
├── 修改总结.md           ← 改动权威文档（v1–v6）
└── MoECLIP-main/        ← 主目录
    ├── README.md        ← 论文原版说明（下载链接）
    ├── train.py / test.py / forward_utils.py / utils.py
    ├── model/           ← 模型代码（moe_adapter.py 为核心）
    ├── dataset/         ← 数据配置 + 14 数据集标注
    └── results/         ← v1–v6 实验结果（v6 待生成）
```

> 注意：真实图片数据集、ViT-L 权重、训练 checkpoint 均未纳入 Git（见 `.gitignore`），换机器部署时需另行传输。
