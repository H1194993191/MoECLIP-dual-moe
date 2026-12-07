# 第一轮文本侧对照

本分支从复现版 `e144e5c` 建立，历史双侧 V1 对应修改版 `5504b5d`。三个变体共用原视觉 MoE、可训练文本投影和数据协议。当前研究问题是普通文本适配能否解释原始 V1 的定位收益。旧分支可用于回查代码和结果，机制解释需要对照实验验证。

| 变体 | 文本编码器的变化 |
|---|---|
| A · `baseline` | 原始文本投影 |
| B · `single_lora` | 第 9、12 块各加一个 rank 36 的 LoRA，固定正交输入矩阵 |
| C · `dual_v1` | 同位置加入历史 V1 的 4 个 rank 8 专家、Top-2 路由和原文本辅助损失 |

B、C 每个变体总计新增 55,296 个可训练参数。公共层先初始化，再创建每组特有模块。训练单独固定数据打乱的生成器。C 与历史 V1 的结构和权重格式兼容，重新训练的随机初始化顺序已对齐 A、B。早期的 `text_only` 会移除视觉 MoE，属于另一个实验。

## 在服务器上运行

激活以前成功复现 MoECLIP 的环境，在本分支根目录运行。将下面的路径替换为服务器实际路径。`--data` 指向同时包含 `VisA` 和 `MVTec` 子目录的数据根目录，`--clip` 指向原 CLIP 主干文件。Windows 和 Linux 可使用同一个 Python 入口。

**如果保留着原始双侧 V1 第 20 轮权重**，先对同一权重做两次 MVTec 推理，只把文本残差系数从 0.1 改为 0。先将 0.1 的结果和历史 MVTec 像素 AP 45.196 对照。结果差异明显时先核对权重、数据及评估环境。

```sh
python run_round1.py diagnose --data "/path/to/data" --clip "/path/to/ViT-L-14-336px.pt" --v1 "/path/to/dual_moe/moe_epoch_20.pth"
```

**新训练先检查，再排正式任务。** `smoke` 让每组训练一个 batch、检查文本梯度、保存并重新加载权重，对一张 MVTec 测试图检查输出是否有限。正式实验首轮按 A、C、B 顺序依次启动，VisA 全量训练 20 轮，Adam 初始学习率 5e-5，batch size 2，seed 111，仅评估第 20 轮。三个新实验总共训练 60 轮。

```sh
python run_round1.py smoke --data "/path/to/data" --clip "/path/to/ViT-L-14-336px.pt"
python run_round1.py train --data "/path/to/data" --clip "/path/to/ViT-L-14-336px.pt"
```

可用 `--variant baseline`、`--variant dual_v1` 或 `--variant single_lora` 单独运行一组。`--dry-run` 预览命令，`--output` 指定独立目录。日志默认位于 `ckpt/round1/train/seed_111/<variant>/MVTec/test.log`。记录 Average 行的四项指标和逐类结果，主看像素 AP，同时检查像素 AUROC 的变化。同一配置的重复运行应使用新目录。历史 V1 权重缺失时可直接运行 smoke。
