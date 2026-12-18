# RF/SFT inference and paired validation

本目录提供推理、验证和画图；配对 PNG 的训练器另见 [SFT.md](SFT.md)。不包含权重、数据或实验产物。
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
  --methods original sft proxy-tv --flow-steps 15 --inner-steps 10 --max-samples 5 --save-images

# 显式改变 NFE，只计算所选方法；可复用相同契约的旧 TV 结果。
bash ilt_flowdps/run_compare_sft.sh \
  --sft-run-dir /path/to/sft-run --original-checkpoint /path/to/step_00035000.pt \
  --target-dir /path/to/layout/png --device cuda:0 \
  --methods sft proxy-tv --flow-steps 10 --max-samples 5 \
  --reuse-results-dir /path/to/previous-comparison --run

bash ilt_flowdps/run_proxy_tv_trace.sh \
  --sft-run-dir /path/to/sft-run --target-dir /path/to/layout/png \
  --device cuda:0 --max-samples 5 --max-iterations 150 --save-every 10 --save-images --run
```

`--flow-steps 0` 沿用训练 NFE，正数覆盖两项 RF 的推理 NFE；`--inner-steps 0` 沿用训练时
每 NFE 的 Adam 次数，正数覆盖两项 RF。先检查原训练契约，再覆盖推理预算；原权重/训练配置不修改。独立 Proxy-TV 固定 150 步，从目标的 FilteredMask logits 初始化并关闭早停。
15×10 与 150 只对齐光学梯度次数，并非相同时间或总前向次数。没有 CG。

## PowerShell：全部可调参数

以下命令列全参数；路径为示例占位值。`Run=$false` 默认仅预检，确认规模后自行改为 true。
对比脚本共 17 个参数：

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
  -InnerSteps 0 `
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

TV 曲线脚本共 15 个参数：

```powershell
& .\ilt_flowdps\run_proxy_tv_trace.ps1 `
  -Python '' `
  -SftRunDir 'D:\experiments\sft-run' `
  -ProxyCheckpoint '' `
  -TargetDir 'D:\data\layout\png' `
  -Device 'cuda:0' `
  -MaxSamples 10 `
  -MaxIterations 150 `
  -SaveEvery 1 `
  -TvWeight 0.01 `
  -BinaryWeight 0.001 `
  -AreaWeight 0.08 `
  -OutputDir '' `
  -SaveImages:$true `
  -AllowProxyBasisMismatch:$false `
  -Run:$false
```

目录、Python、Proxy 和输出规则与对比入口一致。曲线无需 RF 权重或教师 mask，
仅用 SFT JSON 的验证划分和光学契约。MaxIterations、SaveEvery 为正整数，惩罚权重有限且非负。
SaveEvery 默认1，设为 N 时在 N/2N/... 及最后一步保存 mask；指标仍每步计算。
SaveImages=false 仍保存计划内 mask，仅关闭额外印刷图/可视化。

## 输出、计时与复用

对比输出 `per_sample.csv`、`paired_comparison.csv`、`summary.csv/.json`、
`run_config.json`、`run_status.json` 及可选图像。记录 feature/clear IoU、优化时间、
RF NFE、光学梯度次数、权重/目标哈希、Torch/GPU、实际基底及其与训练/权重的匹配情况。
统一用硬 mask 经同一个 Proxy 重前向，再以硬 resist 阈值计算 feature IoU。

计时在 CUDA 同步后开始和结束，包括求解器内部的候选评分及日志；排除加载、warmup、
最终统一评分和图像保存。本仓库入口不指定某台工作站的 GPU 名称、功耗或节流规则，
也不修改系统设置；其时间不能与插入了空闲间隔的本地入口直接比较。

复用旧结果时逐项核对目标哈希/索引/噪声、EMA checkpoint、光学权重、严格加载策略与方法预算。
改变 NFE 或每 NFE 的 TV 次数只使旧 RF 行失效，独立 TV 可复用。混合新旧行还需匹配 Torch、GPU、实际基底、
线程与节流/功耗元数据；完全复用时仅在 CPU 写新汇总。旧结果不修改，来源记录为 `source_run`。

TV 曲线每一步记录当前 hard-mask 印刷 IoU、已检查候选中的 best IoU，以及同一
mask 的几何指标。Flow 每 NFE 记录 TV 完成后、噪声重组前的软端点阈值结果，
该端点不是独立 NFE 预算实验。最终 per_sample.csv 仍评价完整求解后的输出。
两入口用同一 SftRunDir/TargetDir/MaxSamples 时输出相同 sample_manifest.json；
样本 ID/顺序/索引/内容 hash/噪声和 selection_id 完全一致。训练 ID 重叠会拒绝运行。
这些样本用于 SFT 选 best，因此是验证集，不是独立测试，也不能证明排除了 RF 预训练数据。

输出 curve.csv、mean_curve.csv、逐图 history.csv、snapshots.csv、summary.csv，
以及 steps/step_XXXXXX/mask.png。未保存图像的行 mask_saved=false、路径/hash为空。
TV summary 的 best_recorded 与曲线当前步分别记录。失败保留 partial，不覆盖输入或已有非空目录。

时间字段 optimization_seconds（TV）/seconds（Flow）扣除额外快照评分、CPU 几何和存图；
求解器原有的候选评分、日志仍计入。elapsed_seconds/solver_wall_seconds/diagnostic_seconds
另记壁钟与诊断成本。recording_contract 版本不符的旧结果不能当作新结果复用。
TV 候选现在每步评分，因此优化轨迹保持，但返回的 best 可能与旧每10步检查不同。

几何量包括前景4/背景8连通、相对目标周长密度、小孤岛面积比例（100/400/1600 nm²），
以及半径5nm圆盘的开/闭运算残差；几何计算剔除受形态学边界影响的区域。
空/全 mask 标为 geometry_valid=false，复杂度留空；IoU 仍计算。
nm 是1nm/px仿真尺度。这些是筛查指标，不能解释为工艺 MRC 或 shot count；应与 IoU 同时报告。

## 配对时间曲线（CPU）

```bash
python -m ilt_flowdps.benchmark.plot_paired \
  --tv-run /path/to/tv-trace \
  --sft-runs /path/to/sft-nfe4 /path/to/sft-nfe6 /path/to/sft-nfe8 \
  --output /path/to/fresh-analysis --bootstrap-samples 2000 --seed 42
```

全部参数如上，前三项必填，bootstrap-samples 默认2000，seed 默认42。
各 SFT 目录应为 --methods sft 的已完成比较任务，使用同一权重、相同 TV 次数，仅改变 NFE。
TV 可以尚未跑完；脚本冻结 run_status 中已完成的共同前缀，读取稳定的逐样本 history.csv，
不读取正在截断重写的聚合 CSV。缺失步骤、重复预算、样本/环境/光学/记录协议不匹配会报错。
输出需是新目录；脚本不会启动 GPU 或修改来源实验。

输出 time_iou、time_iou_zoom、time_geometry_metrics 的 PNG/SVG，配对逐样本和均值 CSV，
另存完整 SFT 均值、共同样本清单及来源 SHA256。图中只使用同一批完成样本；
置信带用共享目标重采样的95% bootstrap区间，几何缺失时不悄悄缩小分母。
当前绘图入口针对单个 SFT checkpoint 的 NFE 扫描，不将中间端点当作独立预算。
程序无法核实 GPU 是否被其他任务占用，严格速度结论须在空闲 GPU 上串行测量。

所有入口默认严格验证 Proxy 基底指纹；仅显式 `--allow-proxy-basis-mismatch` /
`-AllowProxyBasisMismatch` 可绕过。绕过不修复基底，也不证明数值准确性或复现云端分数。

## CPU 检查

```bash
python -m unittest discover -s ilt_flowdps/tests -v
```

回归覆盖旧/新权重严格加载、冻结 RF、函数式 Adam 与 PixelILT 一致性、NFE 后噪声重组、
同验证 ID/噪声、方法子集、改变 NFE 的复用规则、环境不符拒绝混合、逐步曲线/保存间隔、几何边界情况、诊断计时及失败保存。
测试使用小型 CPU 模型，不启动真实 GPU 或完整训练。
