# Supervised baseline: layout → corrected mask U-Net

最简单的数据驱动基线：用一个标准 U-Net 直接学习
（完整结果与讨论见 [REPORT.md](REPORT.md)）。

```text
layout_XXXXX.png (目标图形)  ──U-Net──▶  mask_XXXXX.png (ILT 优化后掩膜)
```

- 输入：`E:/diffusio4ilt_dataset/layout/png/layout_XXXXX.png`
- 监督目标：`E:/diffusio4ilt_dataset/corrected_mask/png/mask_XXXXX.png`
- 两张图约定相同：**黑 = feature（不透明图形），白 = clear**；
  读取时 `pixel < 128 → 1 (feature)`，`pixel >= 128 → 0 (clear)`。
- 实际数据为 **800×800、1 nm/px、二值图**，共 10,000 对（不是 480×480）。
- 类别划分沿用已有的按 `(config_hash, signature)` 分组 80/10/10 划分：
  `splits.json`（8000 train / 1000 val / 1000 test，0-based 索引，
  `i → layout_{i+1:05d}.png` 与 `mask_{i+1:05d}.png`），组不跨 split。

## 模型规模

`unet.py`：4 级下采样标准 U-Net，`base_channels=32`

| 部分 | 通道 |
|---|---|
| encoder（4 级，每级 2×3×3 conv + GroupNorm(8) + ReLU） | 32 → 64 → 128 → 256 |
| bottleneck（1/16 分辨率） | 512 |
| decoder（转置卷积上采样 + 跳连） | 256 → 128 → 64 → 32 |
| head | 1×1 conv → 1 通道 logits |

- 参数量 **7,762,465**（约 7.76 M，fp32 权重约 31 MB）。
- 理论感受野约 200 px，足以覆盖掩膜相对版图的外扩/辅助图形范围。
- 输入尺寸需能被 16 整除（800×800 和 256×256 都满足）。

## 训练设置

- 随机裁剪 **256×256**（整分辨率，不缩小），用模 800 的环绕采样：
  版图是周期单元，这样图像边缘像素也能被均匀采到且有正确邻域上下文。
- 数据增强：随机水平/垂直翻转 + 旋转 90° 的倍数（8 种二面体变换）。
- 损失：**BCEWithLogits + (1 - soft Dice)**，只约束图形吻合度，无额外加权项。
- 优化器 AdamW，lr 1e-3，weight decay 1e-4，cosine 退火到 1e-5；
  batch 8，20 epochs，AMP fp16，梯度裁剪 1.0。
- 每 epoch 用 100 张均匀抽取的 val 整图（800×800）推理算 feature IoU/Dice，
  保存最优 `best.pt`。

## 运行

```bash
conda activate base_dev
cd D:/Sync/project/diffusion4ilt/Hopkins_ILT

# 训练（默认 20 epochs，约 1 小时）
python supervised_baseline/train_unet.py

# 评估（默认 test split、完整 1000 张、含物理可打印性）
python supervised_baseline/evaluate.py --split test
# 快速抽查
python supervised_baseline/evaluate.py --split test --limit 100
```

## 输出与结果

- **已保存的关键结果快照**（随仓库提交）：`results/`
  - `eval_test.json`：test 集完整指标（1,000 张）
  - `history.jsonl`：每 epoch 训练损失与 val 指标
  - `run_config.json`：本次运行配置
  - `training_curves.png`：训练曲线
  - `examples/example_test_XXXXX.png`：4 组可视化样例（左到右：layout 黑白、
    GT mask 黑白、pred mask 黑白、差图；差图中黑=两者都是 feature，
    红=仅 GT，蓝=仅预测）
- **训练产物**：默认写入 `runs/unet_base32/`（已加入 `.gitignore`，不提交）：
  `best.pt` / `last.pt`（约 31 MB/个，含模型权重、模型配置、训练参数）。
  重新运行 `evaluate.py` 默认把 `eval_{split}.json` 和示例图写到 checkpoint
  所在目录（`--out` 可指定路径）。

## Test 结果摘要（1,000 张，best epoch 16）

| 指标 | 数值 |
|---|---:|
| 掩膜 IoU / Dice（vs ILT GT） | **0.7141 / 0.8325** |
| UNet 掩膜打印 feature IoU / CD | **0.8396 / 6.53 nm** |
| ILT GT 掩膜打印 feature IoU / CD | 0.9452 / 2.41 nm |
| 原始 layout 直接前向 feature IoU / CD | 0.6395 / 20.29 nm |

详见 [REPORT.md](REPORT.md)。

## 评估指标

`evaluate.py` 在 800×800 整图上做一次前向，报告两组指标：

1. **掩膜吻合度**：预测掩膜 vs ILT 修正掩膜（feature IoU / Dice）。
2. **可打印性**（通过冻结的 `HopkinsSurrogate` 前向）：
   把掩膜送入代理模型，把打印出的二值轮廓与 layout 目标比较，
   报告 feature IoU 与轮廓平均距离 CD（nm）。同时列出 ILT GT 掩膜和
   直接用原始 layout 前向的结果作为上下参考。
