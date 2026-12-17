# 监督式 U-Net baseline：layout → corrected mask

本报告汇总最简单的数据驱动基线：用标准 U-Net 直接学习“目标图形 → ILT
优化后掩膜”的映射，并在 held-out test 集（1,000 张）上评估掩膜吻合度和
打印保真度。

## 1. 任务与映射方向

```text
layout_XXXXX.png（目标图形，输入）  ──U-Net──▶  mask_XXXXX.png（ILT 修正掩膜，目标）
```

- 输入目录：`E:/diffusio4ilt_dataset/layout/png/`
- 监督目标：`E:/diffusio4ilt_dataset/corrected_mask/png/`
- 两图约定一致：**黑 = feature（不透明图形），白 = clear**；读取为二值
  数组时 `pixel < 128 → 1 (feature)`，`pixel >= 128 → 0 (clear)`。
- 数据规模：10,000 对，**800 × 800、1 nm/px、二值图**（实际不是 480 × 480）。
- 划分沿用已有的按 `(config_hash, signature)` 分组划分（组不跨 split）：
  train 8,000 / val 1,000 / test 1,000，0-based 索引
  `i → layout_{i+1:05d}.png` / `mask_{i+1:05d}.png`（见 `splits.json`）。
- 训练只使用 train；每 epoch 用 100 张等间隔 val 整图选 checkpoint；
  test 仅做最终评估。

## 2. 模型与训练设置

**模型**：标准 4 级下采样 U-Net（`unet.py`），`base_channels=32`：

| 部分 | 通道数 |
|---|---|
| encoder（每级 2×(3×3 conv + GroupNorm(8) + ReLU)） | 32 → 64 → 128 → 256 |
| bottleneck（1/16 分辨率） | 512 |
| decoder（转置卷积上采样 + 跳连） | 256 → 128 → 64 → 32 |
| head | 1×1 conv → 1 通道 logits |

- 参数量：**7,762,465**（约 7.76 M，fp32 权重约 31 MB）。
- 理论感受野约 200 px，覆盖掩膜相对版图的外扩 halo 与辅助图形范围。

**训练**：

| 项目 | 设置 |
|---|---|
| 输入尺寸 | 训练随机裁剪 256×256（原分辨率），验证/测试整图 800×800 |
| 裁剪方式 | 模 800 环绕采样（版图是周期单元，边缘像素可均匀采到且邻域连续） |
| 数据增强 | 随机水平/垂直翻转 + 旋转 90° 的倍数（8 种二面体变换） |
| 损失 | `BCEWithLogits + (1 - soft Dice)`，仅约束图形吻合度 |
| 优化器 | AdamW，lr 1e-3 → 1e-5（cosine），weight decay 1e-4，梯度裁剪 1.0 |
| batch / epochs | 8 / 20（每 epoch 1,000 步，共 20,000 步） |
| 精度 | AMP fp16 |
| 硬件 / 用时 | RTX 3050 Laptop 4 GB；20 epochs 共 76 min（每 epoch 约 3–4 min） |
| 验证 | 每 epoch 在 100 张 val 整图上算 feature IoU/Dice，保存最优 `best.pt` |

完整配置见 `results/run_config.json` 和 `results/history.jsonl`。

## 3. 训练过程

![training curves](results/training_curves.png)

- 训练损失从 0.603 降到 0.500（train Dice 0.741 → 0.784）。
- 验证指标在 epoch 12 后基本进入平台（val IoU 0.712–0.713、Dice 0.831–0.832），
  epoch 16 取得最优 checkpoint（val IoU **0.7128** / Dice **0.8316**，100 张
  整图子集）。
- 最后一个 epoch 与最优值差距很小（val IoU 0.7127），未见明显过拟合。

## 4. Test 结果（1,000 张）

### 4.1 掩膜吻合度（预测掩膜 vs ILT 修正掩膜）

逐张计算 feature 类 IoU / Dice 后取平均（输出概率阈值 0.5 取硬二值）：

| 指标 | 数值 |
|---|---:|
| feature IoU | **0.7141** |
| feature Dice | **0.8325** |

### 4.2 打印保真度（通过冻结的 Hopkins 代理模型）

把掩膜（1 = feature）送入默认 `HopkinsSurrogate`
（`Hopkins_surrogate/models/k8_cnn_default.pt`）做前向，得到打印轮廓
（`printed`，1 = feature），与 layout 目标比较 feature IoU 和轮廓平均距离
CD（nm）；1,000 张 test 图平均：

| 掩膜来源 | printed feature IoU | 轮廓 CD (nm) |
|---|---:|---:|
| **UNet 预测掩膜** | **0.8396** | **6.53** |
| ILT 真值掩膜（参考上限） | 0.9452 | 2.41 |
| 直接用原始 layout 前向（基线） | 0.6395 | 20.29 |

- 相比原始 layout 前向基线：printed feature IoU **0.6395 → 0.8396**
  （+0.200），CD **20.29 → 6.53 nm**（−68%）。
- 以 ILT 真值为上限，UNet 在代理模型下补回了约 66% 的 IoU 差距、
  约 77% 的 CD 差距。
- 掩膜 IoU（0.71）明显低于打印 IoU（0.84）：真值掩膜中包含细碎的不规则
  边界和大范围辅助图形，UNet 预测更平滑；但这些细微差异大多落在
  光学/光刻胶截止频率以下，对最终打印轮廓影响较小。

## 5. 可视化示例

每张图从左到右为：**layout 目标（黑白）| ILT GT 掩膜（黑白）|
UNet 预测掩膜（黑白）| 差图**。差图中黑色 = 两者都是 feature，
红色 = 仅 GT 有，蓝色 = 仅预测有。

![test 00002](results/examples/example_test_00002.png)
![test 02444](results/examples/example_test_02444.png)
![test 04917](results/examples/example_test_04917.png)
![test 07266](results/examples/example_test_07266.png)

可以看到预测复现了主要图形的外扩偏置、圆角以及 SRAF 辅助图形；
主要误差是拐角更平滑、部分细小 SRAF/凹槽被漏掉或连成一片（差图中的
红/蓝小区域）。

## 6. 结论与局限

- 一个约 7.8 M 参数的标准 U-Net、仅用 BCE + Dice 形状损失，就能一次性
  （800×800 整图前向约 76 ms/张，GPU）学到布局到 ILT 修正掩膜的映射，
  打印保真度大幅优于原始 layout 基线，方向与数据管线已经验证正确。
- 与 ILT 真值仍有差距：监督目标本身是 600 步 ILT 输出的硬二值掩膜，
  包含大量细碎、非唯一的最优细节；直接从像素级 Dice/BCE 学习倾向于
  给出平滑的“平均”解，掩膜像素 IoU 约 0.71。
- 现有超参数下 20 epochs 后验证指标已平台，继续加 epoch 收益有限。
  如需进一步提升，可考虑（本次未做）：更大 crop/更强容量、在损失中
  加入代理模型前向的可微打印损失、多尺度细节监督或后处理。

## 7. 文件与复现

```text
supervised_baseline/
├─ unet.py                 # U-Net 结构（base=32，7.76M 参数）
├─ train_unet.py           # 训练脚本
├─ evaluate.py             # 评估脚本（掩膜指标 + 代理模型打印保真度）
├─ splits.json             # 8000/1000/1000 划分（0-based）
├─ README.md               # 使用说明
├─ REPORT.md               # 本报告
└─ results/                # 本次 baseline 的关键结果快照
   ├─ eval_test.json       # test 指标（机器可读）
   ├─ history.jsonl        # 每 epoch 训练/验证记录
   ├─ run_config.json      # 本次运行配置
   ├─ training_curves.png  # 训练曲线
   └─ examples/            # 4 组 layout/GT/pred/diff 示例图
```

复现命令：

```bash
conda activate base_dev
cd D:/Sync/project/diffusion4ilt/Hopkins_ILT

# 训练（约 76 min，RTX 3050 Laptop）
python supervised_baseline/train_unet.py

# 在 test 集上评估并生成指标与示例图
python supervised_baseline/evaluate.py --split test
```

注：checkpoint `best.pt`（约 30 MB）保留在本地
`supervised_baseline/runs/unet_base32/best.pt`，未上传 GitHub（`runs/`
已在 `.gitignore` 中忽略）；使用同一份数据运行训练脚本即可复现。
