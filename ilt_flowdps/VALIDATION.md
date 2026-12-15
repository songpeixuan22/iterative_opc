# RF/SFT inference and paired validation

本目录提供推理与验证代码，不包含 SFT 训练器、权重、数据或本机实验产物。
沿用 README 的安装方式和已激活的 Python 环境；不依赖 CT 或任何离线激活脚本。

## 数据与权重

单图推理可通过 `run_benchmark.sh/.ps1` 加载原始 RF 或 SFT 权重，选择
`proxy-flowdps`、`flow-inner-solver=proxy-tv`、`signed/feature-low` 及所需步数。
换成 SFT 权重不会改变求解器。旧模型的极性应按其训练约定显式设置。

配对验证需要一个 SFT 运行目录，其中保存 `run_config.json` 和默认的 `best.pt`。
只读取配置中的推理字段，无需教师 mask 或训练代码。支持 `final` / `late-tv` 运行记录，
二者推理均执行完整采样过程。配置记录须包含：

- `config`：`image_size`、`pairing`、`seed`、`flow_steps`、`inner_steps`、`inner_solver=proxy-tv`；
  可包含 `inference_budget` 以及监督模式字段。
- `contract`：互斥的 `train_ids` / `validation_ids`、`proxy_tv` 完整优化配置、
  `optics.checkpoint_sha256` / `actual_basis` / `expected_basis`。
- `source_checkpoint.sha256`：原始 RF 权重的 SHA256。
- SFT checkpoint 的 `training_phase=sft_flowdps` 和 `training_contract` 须与配置一致。

目标目录必须包含原数据集全量 ID，按保存的验证 ID 顺序取前 N 张，0 表示全部。
不重新抽样。`pairing=number` 读取平铺目录，以文件名末尾数字匹配（忽略前缀和前导零）；
`relative_path` 按相对路径匹配。输入为匹配网格的黑图形、白背景二值灰度 PNG，不缩放。
噪声固定为 `(seed + 1000000 + 完整数据集索引) % 2**63`，两项 RF 共用同一噪声。
运行时保存逐图内容 SHA256；若原云端没有逐图哈希，不能据此证明跨端 PNG 字节一致。

## Linux 对比命令

```bash
# 默认仅做 CPU 预检。加 --run 才开始计算。
bash ilt_flowdps/run_compare_sft.sh \
  --sft-run-dir /path/to/sft-run --original-checkpoint /path/to/step_00035000.pt \
  --sft-checkpoint /path/to/sft-run/best.pt \
  --proxy-checkpoint Hopkins_surrogate/models/k8_cnn_default.pt \
  --target-dir /path/to/layout/png --device cuda:0 \
  --methods original sft proxy-tv --flow-steps 15 --max-samples 5 --save-images

# 显式改变 NFE，只计算所选方法；可复用相同契约的旧 TV 结果。
bash ilt_flowdps/run_compare_sft.sh \
  --sft-run-dir /path/to/sft-run --original-checkpoint /path/to/step_00035000.pt \
  --target-dir /path/to/layout/png --device cuda:0 \
  --methods sft proxy-tv --flow-steps 10 --max-samples 5 \
  --reuse-results-dir /path/to/previous-comparison --run

bash ilt_flowdps/run_proxy_tv_trace.sh \
  --sft-run-dir /path/to/sft-run --target-dir /path/to/layout/png \
  --device cuda:0 --max-samples 5 --max-iterations 150 --save-images --run
```

`--flow-steps 0` 沿用训练 NFE，正数覆盖两项 RF 的推理 NFE；每 NFE 的 Adam 次数仍从
训练配置读取。独立 Proxy-TV 固定 150 步，从目标的 FilteredMask logits 初始化并关闭早停。
15×10 与 150 只对齐光学梯度次数，并非相同时间或总前向次数。没有 CG。

## PowerShell：全部可调参数

以下命令列全参数；路径为示例占位值。`Run=$false` 默认仅预检，确认规模后自行改为 true。
对比脚本共 16 个参数：

```powershell
& .\ilt_flowdps\run_compare_sft.ps1 `
  -Python '' `
  -SftRunDir 'D:\experiments\sft-run' `
  -OriginalCheckpoint 'D:\weights\step_00035000.pt' `
  -SftCheckpoint '' `
  -ProxyCheckpoint '' `
  -TargetDir 'D:\data\layout\png' `
  -Device 'cuda:0' `
  -Methods @('original','sft','proxy-tv') `
  -FlowSteps 0 `
  -ReuseResultsDir '' `
  -MaxSamples 10 `
  -OutputDir '' `
  -ReportEvery 1 `
  -SaveImages:$true `
  -AllowProxyBasisMismatch:$false `
  -Run:$false
```

`SftRunDir`、`TargetDir` 必填；Python 空值使用当前 `python`，原始权重空值使用
`ilt_flowdps/checkpoints/rf_latest.pt`，SFT 权重空值使用运行目录的 `best.pt`，
Proxy 权重空值使用仓库的 `k8_cnn_default.pt`，OutputDir 空值创建新时间戳目录。
其余默认值如上。Methods 可选任意非空子集且不可重复，ReportEvery 按样本数播报。
CLI 的 `max-samples` 默认 0，PS 默认 10；两者均可显式选 0 运行全验证集。

TV 曲线脚本共 14 个参数：

```powershell
& .\ilt_flowdps\run_proxy_tv_trace.ps1 `
  -Python '' `
  -SftRunDir 'D:\experiments\sft-run' `
  -ProxyCheckpoint '' `
  -TargetDir 'D:\data\layout\png' `
  -Device 'cuda:0' `
  -MaxSamples 10 `
  -MaxIterations 150 `
  -TvWeight 0.01 `
  -BinaryWeight 0.001 `
  -AreaWeight 0.08 `
  -OutputDir '' `
  -SaveImages:$true `
  -AllowProxyBasisMismatch:$false `
  -Run:$false
```

目录、Python、Proxy 和输出规则与对比入口一致。曲线无需 RF 权重或教师 mask，
仅用 SFT JSON 的验证划分和光学契约。MaxIterations 为正数，惩罚权重有限且非负。

## 输出、计时与复用

对比输出 `per_sample.csv`、`paired_comparison.csv`、`summary.csv/.json`、
`run_config.json`、`run_status.json` 及可选图像。记录 feature/clear IoU、优化时间、
RF NFE、光学梯度次数、权重/目标哈希、Torch/GPU、实际基底及其与训练/权重的匹配情况。
统一用硬 mask 经同一个 Proxy 重前向，再以硬 resist 阈值计算 feature IoU。

计时在 CUDA 同步后开始和结束，包括求解器内部的候选评分及日志；排除加载、warmup、
最终统一评分和图像保存。本仓库入口不指定某台工作站的 GPU 名称、功耗或节流规则，
也不修改系统设置；其时间不能与插入了空闲间隔的本地入口直接比较。

复用旧结果时逐项核对目标哈希/索引/噪声、EMA checkpoint、光学权重、严格加载策略与方法预算。
改变 NFE 只使旧 RF 行失效，独立 TV 可复用。混合新旧行还需匹配 Torch、GPU、实际基底、
线程与节流/功耗元数据；完全复用时仅在 CPU 写新汇总。旧结果不修改，来源记录为 `source_run`。

TV 曲线每 10 步及最后一步记录当前 IoU、已检查候选中的 best IoU、累计/区间秒数，
输出 `curve.csv`、`mean_curve.csv`、逐图 `history.csv` 和 `summary.csv`。逐图计时从零开始，
包括初始化、内部评分及先前记录 I/O。10/20/... 的候选检查时刻与旧默认 1/11/... 不同，
优化轨迹不变，但最优候选可能不同。保存图像对应 best_recorded，曲线 `iou` 对应当前步。
失败保留 partial 并标记状态，不覆盖输入或已有非空结果目录。

所有入口默认严格验证 Proxy 基底指纹；仅显式 `--allow-proxy-basis-mismatch` /
`-AllowProxyBasisMismatch` 可绕过。绕过不修复基底，也不证明数值准确性或复现云端分数。

## CPU 检查

```bash
python -m unittest discover -s ilt_flowdps/tests -v
```

回归覆盖旧/新权重严格加载、冻结 RF、函数式 Adam 与 PixelILT 一致性、NFE 后噪声重组、
同验证 ID/噪声、方法子集、改变 NFE 的复用规则、环境不符拒绝混合、10 步曲线和失败保存。
测试使用小型 CPU 模型，不启动真实 GPU 或完整训练。
