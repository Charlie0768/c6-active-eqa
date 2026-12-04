# v2 工作站交接（2026-12-04）

## 本次实测

在 Linux RTX 5090 D V2 24 GB 上，使用 Qwen3-VL-8B-Instruct BF16、PyTorch 2.9.1+cu130、Transformers 4.57.3 与 Habitat-Sim 0.3.3 headless。以种子 `20261204` 在两个开发场景各随机抽一题，再从其余开发题抽一题。每题配对比较 B1 随机、B2 问题引导、B3 语义地图，最多 20 步、最多 4 张回答图。动作种子为 17，初始早停阈值为 0.80，尚未完成 v2 开发集校准。

| 组别 | 语义答案正确 | 答对且引用充分 |
|---|---:|---:|
| B1 随机 | 1/3 | 1/3 |
| B2 问题引导 | 2/3 | 1/3 |
| B3 语义地图 | 2/3 | 1/3 |

这三题没有观察到严格的 B3 > B2 > B1。书桌题三组答对并引用同一张有效图。擦手巾题 B1 弃答，B2 和 B3 把目标错认成台面上的清洁布。椅子题的 `round` 与参考答案 `Circular` 语义相符；B2 的引用未清楚拍到目标椅子，B3 的引用只拍到疑似椅背，均不算引用充分。现有规则匹配漏判了 `round`，以[逐题人工复核](../data/v2_pilot_20261204/manual-review.csv)为准。三题为诊断样本，不能推断 59 题的排序。59 题正式批次和早停消融均未启动。

## 为什么慢，哪些提速通过了验证

- 典型四图请求实测 48.87 秒，图像编码占 46.77 秒，原始视觉块投影的 `Conv3d` 占 46.69 秒；CPU 图像和文本预处理约 0.07 秒。
- 原始 `Conv3d` 逐图计算与成批计算在四个测试画面上逐位相同；重新排列两张仍逐位相同。缓存以实际输入张量的形状、精度和 SHA-256 区分图块，只复用相同数据上原算子的结果。视觉编码器的后续计算、问题、图片、动作、权重、精度和早停规则保留。目标解析与全景调用也只在提示、按序图像哈希及生成参数完全相同时复用。
- 擦手巾题三组重放从 **890.76 秒降至 300.46 秒**（约 2.96 倍）。三个回合的原始答案、置信度、选帧、引用、动作、逐帧内容、模型决策和停止原因一致。[原算子缓存对照](../data/v2_pilot_20261204/parity-exact.json)
- 两组评分并批从 94.04 秒到 92.74 秒，评分相同但省时很少。用 FP32 线性层替换原卷积虽能把九个回合从 1779.27 秒降至 149.19 秒，却改变了两个回答，其中一个回合改变了轨迹和早停，因此未采用。[微基准](../data/v2_pilot_20261204/benchmarks.json) · [被拒绝的算子对照](../data/v2_pilot_20261204/parity-rejected-linear.json)

按这道重放题估算，59 题**仅跑核心三组**约 5 小时。此估算来自一道题，实际速度取决于轨迹重叠程度和早停；未包含五组全量、开发集校准、消融或额外评分。单次预约三小时，优先完成 12 题开发集、核对更多配对结果，再规划正式运行。

## 下次上机

如果只有 Windows 成员在场，按 [Windows 交接清单](NEXT_SESSION_WINDOWS.md) 准备离线资料。随后完成的 B3 版本对照见 [8 题配对试跑](../data/v1_v2_paired_20261204/README.md)。

1. 预约前在 Mac 或获准的移动盘准备下表资源。工作站重启会清空个人环境、代码和结果。
2. 拉取本分支。继续在上次已保存的 Git 目录工作时，用 `git switch v2-active-eqa` 和 `git pull --ff-only`；新目录用：

   ```bash
   git clone --branch v2-active-eqa https://github.com/Charlie0768/c6-active-eqa.git
   cd c6-active-eqa
   ```

3. 从获准的持久盘恢复离线环境；将模型、场景和已有运行目录复制到仓库根目录下的相对路径。此 Linux 包在课程环境的 PyTorch 2.9.1+cu130 上验过，其他机器按[标准机房手册](WORKSTATION_V2_RUNBOOK.md)安装。

   ```bash
   bash scripts/workstation_v2/restore_env.sh /path/to/offline-restore
   .venv/bin/python scripts/workstation_v2/verify_inputs.py --split both --check-model
   ```

4. 开始一个新的缓存版开发运行。命令会先检查已提交的配对验证；同一运行目录可用同样的参数续跑。用 tmux 留住终端，每个完成的回合都会保存一个 `result.json`。

   ```bash
   .venv/bin/python scripts/workstation_v2/run_cached.py run \
     --split development --run runs/v2-cache-dev-calibration --backend cuda \
     --model models/workstation-qwen3-vl-8b \
     --habitat-python runs/habitat-env-flat/bin/python \
     --conditions B1_random B2_guided B3_semantic_map \
     --budget 20 --max-frames 4 --confidence-threshold 0.80
   ```

5. 12 题开发集完成后再评测、核查引用和校准。以下评测使用规则兜底，不能代替人工证据核对或正式 LLM-Match。

   ```bash
   .venv/bin/python scripts/run_active_eqa.py evaluate \
     --run runs/v2-cache-dev-calibration --judge-backend none
   .venv/bin/python scripts/run_active_eqa.py calibrate \
     --eval-json runs/v2-cache-dev-calibration/eval/evaluation.json \
     --condition B3_semantic_map --alpha 0.15 \
     --output runs/v2-cache-dev-calibration/calibrated_tau.json
   ```

   保留冻结出的阈值和设置，再用同一缓存入口运行正式集（`--split test`、新 `--run`、`--confidence-threshold` 填已保存阈值）。正式五组协议需包含 B0 和 B1 前沿组；只跑三组的试验单独标注。结束前预留 20–30 分钟，先停止进程，再把完整 `runs/<运行目录>/` 拷走。即使 `batch_results.json` 尚未生成，也保留每个回合的 `result.json`、帧、日志和 `run_config.json`。

## 不进 Git 的资料

| 资料 | 放置位置或来源 |
|---|---|
| 8B 权重和配置，约 17.5 GB | `models/workstation-qwen3-vl-8b/`。Hugging Face 固定修订 `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`；[逐文件 SHA-256](../data/v2_pilot_20261204/model-manifest.json)。在进机房前下载或直接拷贝。 |
| 2 个开发和 6 个正式 HM3D 场景及 OpenEQA 参考答案，约 318 MiB | `data/raw/route-a/`。来自两份 Mac 输入 ZIP；[17 个文件清单](../data/v2_pilot_20261204/input-manifest.json)。场景只在获准的设备间传递。 |
| Linux 离线环境，约 814 MiB | `offline-restore/`，包括 Habitat 0.3.3 打包环境、Python wheel 和校验清单；Git 只记录[固定依赖](../data/v2_pilot_20261204/requirements-linux.txt)。 |
| 原始运行结果与回放 | `runs/v2-pilot-rank-20261204/`、`runs/v2-pilot-fast-patch-20261204/`、`runs/v2-pilot-exact-cache-20261204/`、`runs/v2-formal-20261204/`。最后一个目录仅有本次中断的开发批次，正式数据尚未运行。工作站备份名为 `run-state-20261204.tar.gz`，需在退出前拷出。Git 中有人工评分、调用计时和配对验证结果。 |

额外诊断脚本在 [scripts/workstation_v2](../scripts/workstation_v2)；重做采样用 `pilot_rank.py`，复核等价用 `compare_replays.py`。原始卷积是缓存入口的唯一算子。线性替代代码仅用于复现实验中被拒绝的方案。
