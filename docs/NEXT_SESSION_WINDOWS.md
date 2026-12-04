# 下次机房实验准备（Windows 成员）

Windows 电脑负责下载、校验和携带文件。实验在机房 Linux RTX 5090 工作站上跑，Windows 无需安装 CUDA、Habitat 或 WSL。这次从 GitHub 的 `v2-active-eqa` 分支继续。59 题正式集尚未启动。

## 预约前在 Windows 做完

1. 从上次工作站把 `c6-next-session-20261204` 整个目录拷到 Windows 可访问且下次机房也能读取的位置，例如获准的移动 SSD。工作站上的原目录会随重启清空。准备至少 32 GB 可用空间，优先使用 exFAT 移动盘。模型有超过 4 GB 的单个权重文件，FAT32 放不下。出发前在 Windows 打开盘，确认下表文件都在。
2. 用 PowerShell 校验。如果盘符不同，先替换命令中的路径。迁移后再次校验可发现拷贝中断或文件损坏。

   ```powershell
   Set-Location -LiteralPath 'E:\c6-next-session-20261204'
   Get-Content -LiteralPath .\SHA256SUMS | ForEach-Object {
       $expected, $relativePath = $_ -split '  ', 2
       $actual = (Get-FileHash -LiteralPath $relativePath -Algorithm SHA256).Hash
       if ($actual -ne $expected) { throw "SHA-256 mismatch: $relativePath" }
   }
   ```

3. 确认能打开本仓库的 `v2-active-eqa` 分支。机房网络不通时可用交接目录里的最新 Git bundle。若只缺模型，可提前在 Windows 用已安装的 `hf` 补下固定版本，目标目录在交接目录下。其余清单用 [场景和参考答案哈希](../data/v2_pilot_20261204/input-manifest.json) 和 [模型哈希](../data/v2_pilot_20261204/model-manifest.json) 核对。 [固定模型版本](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/tree/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b) · [Hugging Face CLI 文档](https://huggingface.co/docs/huggingface_hub/en/guides/cli)

   ```powershell
   hf download Qwen/Qwen3-VL-8B-Instruct --revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b --local-dir .\models\workstation-qwen3-vl-8b
   ```

| 交接目录里的文件 | 大小 | 用途 |
|---|---:|---|
| `c6-v2.bundle` | 约 1 MB | 可离线克隆的 `v2-active-eqa`，包含本清单 |
| `c6-hm3d-route-a.tar.gz` | 约 300 MB | 两个开发场景、六个正式场景及 OpenEQA 参考答案，按仓库路径打包 |
| `offline-restore/` | 约 814 MiB | Linux x86-64 Habitat-Sim 0.3.3、固定 Python wheels 及内部校验文件 |
| `models/workstation-qwen3-vl-8b/` | 约 17.5 GB | Qwen3-VL-8B-Instruct BF16，含 4 个权重分片 |
| `results/` | 约 174 MiB | 两轮原始日志、轨迹、引用画面和先前部分开发结果 |
| `SHA256SUMS` | 数 KB | 文件清单和 SHA-256 |

若只保留了原始 ZIP，两份都带上，文件名是 `c6-workstation-email(1).zip` 和 `c6-formal-59-minival-scenes (2).zip`。在 Linux 仓库根目录解包，只提取清单里的 17 个输入文件。把 `kit` 指向两个 ZIP 所在的目录，再用下段命令；目录里已有 `c6-hm3d-route-a.tar.gz` 时直接走后面的恢复步骤。

```bash
scratch=$(mktemp -d)
unzip -j "$kit/c6-workstation-email(1).zip" c6-workstation-inputs.tar.gz -d "$scratch"
python3 -c 'import json; print("\n".join(f["path"] for f in json.load(open("data/v2_pilot_20261204/input-manifest.json"))["files"] if f["split"] != "test"))' > "$scratch/dev-files.txt"
tar -xzf "$scratch/c6-workstation-inputs.tar.gz" -T "$scratch/dev-files.txt"
unzip -o "$kit/c6-formal-59-minival-scenes (2).zip" 'data/raw/route-a/minival/*' -d .
```

## 上机前 30 分钟恢复和预检

下面在机房的 **Linux 终端** 执行。先检查 `nvidia-smi`，确认能看到 RTX 5090，再确认工作目录至少有约 40 GB 空间。`kit` 填交接目录的实际 Linux 路径。联网和离线两条克隆命令任选一条。

```bash
read -r -p '交接目录的 Linux 绝对路径: ' kit
nvidia-smi
df -h .

# 联网
git clone --branch v2-active-eqa https://github.com/Charlie0768/c6-active-eqa.git c6-active-eqa-v2
# 离线
# git clone --branch v2-active-eqa "$kit/c6-v2.bundle" c6-active-eqa-v2
cd c6-active-eqa-v2
git rev-parse --short HEAD

tar -xzf "$kit/c6-hm3d-route-a.tar.gz"
mkdir -p models
cp -R "$kit/models/workstation-qwen3-vl-8b" models/
bash scripts/workstation_v2/restore_env.sh "$kit/offline-restore"
.venv/bin/python scripts/workstation_v2/verify_inputs.py --split both --check-model
.venv/bin/python -c 'import torch; print(torch.cuda.get_device_name(0), torch.__version__); assert torch.cuda.is_bf16_supported()'
```

离线环境依赖机房现成的 `/opt/dda5001/venv/bin/python3` 和 `torch 2.9.1+cu130`。若检测不到显卡，先找机房管理员检查服务器；若换了课程镜像或路径，按 [Linux 环境安装说明](WORKSTATION_V2_RUNBOOK.md#3-建两个-python-环境)恢复，记录实际软件版本。若只是输入校验失败，按报错补齐对应文件。

用已验证的开发题跑一次端到端检查。出现 `[DONE 1/1]` 且生成 `result.json`，说明模型、渲染和结果写入已跑通。

```bash
.venv/bin/python -u scripts/workstation_v2/run_cached.py run \
  --split development --question-id c3054a94-e904-4bb5-b7b7-47b14d052d85 \
  --run runs/v2-cache-smoke --backend cuda --model models/workstation-qwen3-vl-8b \
  --habitat-python runs/habitat-env-flat/bin/python --conditions B3_semantic_map \
  --budget 20 --max-frames 4 --confidence-threshold 0.80
```

## 预检通过后开跑

第一次用新的缓存开发目录。此前的部分开发批次采用未缓存五组配置，这次三组开发批次使用下面的独立目录。若已有同名缓存开发批次，从之前的离机备份恢复原目录后，原样重跑命令，程序会跳过已经写出 `result.json` 的回合。

```bash
tmux new -s c6-dev
```

进入 tmux 后，在仓库根目录执行：

```bash
set -o pipefail
mkdir -p runs/v2-cache-dev-calibration
.venv/bin/python -u scripts/workstation_v2/run_cached.py run \
  --split development --run runs/v2-cache-dev-calibration --backend cuda \
  --model models/workstation-qwen3-vl-8b --habitat-python runs/habitat-env-flat/bin/python \
  --conditions B1_random B2_guided B3_semantic_map \
  --budget 20 --max-frames 4 --confidence-threshold 0.80 \
  2>&1 | tee -a runs/v2-cache-dev-calibration/console.log
```

12 题 × 3 组有 36 个回合。三小时预约优先跑完这批并核对证据，再用开发集校准 B3 早停。正式批次使用冻结的阈值和单独目录，五组命令见 [Linux 操作手册](WORKSTATION_V2_RUNBOOK.md) 和 [缓存交接说明](V2_WORKSTATION_HANDOFF.md#下次上机)。规则评分只作开发诊断；正式评分用 OpenEQA LLM-Match 和人工证据抽查。

## 到点前带走成果

离清空还有 25 分钟时开始收尾。等当前回合写出 `[DONE]` 后，若还有未完成回合，在 tmux 里按 `Ctrl+C`，等终端返回。即使批次没结束，已经落盘的回合也可以续跑。先确认 `kit` 在移动盘或其他持久存储里，再把运行目录打包到那里。

```bash
stamp=$(date +%Y%m%d-%H%M%S)
bundle="v2-cache-dev-$stamp.tar.gz"
tar -czf "$kit/$bundle" runs/v2-cache-dev-calibration
(cd "$kit" && sha256sum "$bundle" > "$bundle.sha256" && sha256sum -c "$bundle.sha256")
```

后续在同一分支的 Linux 仓库根目录解包，用相同参数从原目录续跑。新打包结果包含 `run_config.json`、逐回合 `result.json`、帧和日志。参见 [上次 8 题配对结果](../data/v1_v2_paired_20261204/README.md)。
