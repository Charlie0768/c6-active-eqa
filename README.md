# OpenEQA · 在住宅里找证据再回答

本项目研究在 20 步环境动作预算内，根据问题探索住宅能否比随机走动更有效地找到证据并答对。正式实验采用课程 C6 的路线 A。[课程要求](https://nlp-course-cuhksz.github.io/final-project.html)

## v3.4 正式结果

在冻结的 59 道 OpenEQA 题和 6 套 HM3D 测试住宅上，共评估 413 个 episode。B3 跑满 20 步时的 LLM-Match 为 67.4%，比随机探索高 13.6 个百分点。开启提前停止后，平均动作数降至 12.9（减少 35.5%），LLM-Match 为 64.4%，效率分数为 43.5%。

[正式评估和统计检验](docs/HM3D_FORMAL_RESULTS_V3.md) · [论文](report/main.pdf) · [海报](report/poster.pdf) · [4 分钟讲稿](report/PITCH_4min.docx)

## v1/v2 实验记录与工作站流程

下次由 Windows 成员准备时，请先看 [三小时机房准备清单](docs/NEXT_SESSION_WINDOWS.md)。同一 8B 模型下的 v1/v2 B3 对照见 [8 题配对试跑](data/v1_v2_paired_20261204/README.md)。

v2 的 5090 实测、精确缓存入口与三小时续跑流程见 [v2 工作站交接](docs/V2_WORKSTATION_HANDOFF.md)。下文的 59 题四组结果属于 v1，当时尚未启动 v2 的 59 题正式批次。

截至 2026-12-01，已完成冻结的 59 道 OpenEQA 题在 6 套 HM3D 住宅中的四组对照，共 236 条结果，均已完成答案评分与引用审核。各组使用相同的 Qwen3-VL-2B-Instruct MLX 4-bit 回答模型。

| 组别 | 答案正确 | 答对且引用充分 | 每题用时中位数 |
|---|---:|---:|---:|
| B0 原地 | 4/59 | 0/59 | 1.82 秒 |
| B1 随机走 | 10/59 | 9/59 | 9.23 秒 |
| B2 问题引导 | 5/59 | 1/59 | 45.38 秒 |
| B3 引导加记忆 | 6/59 | 3/59 | 53.88 秒 |

随机组的两项正确率在本批测试中最高。随机组只使用一个种子，59 题中有 49 题的参考路线只需转向。主动组均走满 20 步，这批结果衡量固定预算内能否答对并给出证据。B1 每题调用模型 1 次，B2 和 B3 各调用 21 次。[正式结果与限制](docs/HM3D_FORMAL_RESULTS.md)

课程中文版报告已本地编译为三页。课程展示下一步是用已有轨迹制作四组的俯视路线和第一人称对照回放。[中文报告记录](logs/2026-12-01-hm3d-report-zh.md)

## 遇到的问题

| 环节 | 正式测试中的例子 |
|---|---|
| 探索没拍到 | 微波炉题中，B2 连续前进 20 步，目标一直没入镜。 |
| 拍到了却没选中 | 挂钟题中，B3 第 1 步拍到证据，等距选帧只保留第 0、7、13、20 步。 |
| 看到了仍答错 | 车身颜色题中，B2 选中并引用了能看到深蓝车身的照片，结果答成黑色。 |

第二套开发住宅的 4 道题也暴露了读图问题。单张人工核对的证据图、证据图混入三张首帧、单图直接短答，三种设置均为 **0/4**。第一套开发住宅此前用同一组证据图比较 2B 和 4B，单图分别答对 2/5 和 1/5。这些小样本支持优先检查读图能力，也说明模型规模增加后仍需实测。[第二套住宅诊断](logs/2026-12-01-hm3d-dev-reader-diagnosis.md) · [第一套住宅对照](logs/2026-11-29-hm3d-reader-one-vs-four.md)

## 机房运行步骤

目标机器为 **Linux + 单张 RTX 5090 D v2 24 GB**。机房主线是 **9 道题做 2B/8B 读图对照 → 2 道留档题做固定 4 图、按问题选 4/8 图对照 → 最多 12 道开发题做导航对照**。预留最后 30 分钟导出和拷回。CUDA 与 Linux EGL 的整机吞吐待现场实测。[显卡规格](https://www.nvidia.cn/geforce/graphics-cards/50-series/rtx-5090-d-v2/) · [8B 权重](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/tree/main)

### 1. 离开 Mac 前准备开发包

在已有 C6 数据的 **Mac 仓库根目录**执行。开发包包含两所住宅的 GLB 与导航网格、核对过的截图与两道题的留档轨迹，以及官方题库。压缩包只在获准的设备间传递。模型权重到机房再下载。

```bash
mkdir -p "$HOME/c6-transfer"
tar -czf "$HOME/c6-transfer/c6-workstation-inputs.tar.gz" \
  data/raw/route-a/open-eqa-v0.json \
  data/raw/route-a/example/GLAQ4DNUx5U.basis.glb \
  data/raw/route-a/example/GLAQ4DNUx5U.basis.navmesh \
  data/raw/route-a/minival/00806-tQ5s4ShP627 \
  runs/2026-11-29-hm3d-reader/results.json \
  runs/2026-11-29-hm3d-reader/views \
  runs/2026-11-30-hm3d-dev-reachability/replay \
  runs/hm3d-b3-final-20261130
(
  cd "$HOME/c6-transfer" &&
  shasum -a 256 c6-workstation-inputs.tar.gz > c6-workstation-inputs.tar.gz.sha256 &&
  tar -tzf c6-workstation-inputs.tar.gz > c6-workstation-inputs.files.txt
)
```

若工作站支持 SSH，在 Mac 把 `your_user@lab_host` 改成自己的账号和主机后传包。也可以把三个文件放到 U 盘，在机房复制到 `~/c6-transfer`。开发住宅是原先已验收的文件。需要重新取得住宅素材时，用已授权账号从 Matterport 获取对应住宅资产。[HM3D 申请与下载](https://github.com/matterport/habitat-matterport-3dresearch)

```bash
LAB='your_user@lab_host'
ssh "$LAB" 'mkdir -p ~/c6-transfer'
scp "$HOME"/c6-transfer/c6-workstation-inputs.* "$LAB:~/c6-transfer/"
```

如果 GitHub 上的版本还没有 `scripts/hm3d_workstation.py`，在 **Mac** 把本地已提交的版本一并带走。完整 Git bundle 只包含已提交代码与文档。

```bash
git bundle create "$HOME/c6-transfer/c6-workstation-code.bundle" HEAD
git bundle verify "$HOME/c6-transfer/c6-workstation-code.bundle"
scp "$HOME/c6-transfer/c6-workstation-code.bundle" "$LAB:~/c6-transfer/"
```

### 2. 到机房 clone、核对 GPU、解包

以下机房命令都用 **Bash**。打开终端后执行，已有仓库时进入原目录并核对当前提交。

```bash
mkdir -p "$HOME/work"
cd "$HOME/work"
git clone https://github.com/Charlie0768/c6-active-eqa.git
cd c6-active-eqa
if [ ! -f scripts/hm3d_workstation.py ]; then
  git fetch "$HOME/c6-transfer/c6-workstation-code.bundle" HEAD &&
  git merge --ff-only FETCH_HEAD
fi
test -f scripts/hm3d_workstation.py
git status --short --branch
git rev-parse HEAD
nvidia-smi
df -h .
mkdir -p runs
(
  cd "$HOME/c6-transfer" &&
  sha256sum -c c6-workstation-inputs.tar.gz.sha256
) && tar -xzf "$HOME/c6-transfer/c6-workstation-inputs.tar.gz"
```

建议至少留 40 GB 可用磁盘空间。官方题库已随开发包带上。仅在题库文件确实缺失时用下列命令补齐，离线实验还需要开发包里的原始截图和轨迹。[OpenEQA 题库](https://github.com/facebookresearch/open-eqa/tree/main/data)

```bash
mkdir -p data/raw/route-a
curl -fL --retry 3 \
  https://raw.githubusercontent.com/facebookresearch/open-eqa/main/data/open-eqa-v0.json \
  -o data/raw/route-a/open-eqa-v0.json
printf '%s  %s\n' a64dd101133213fa3b5ca31e5af8216662471aa34894b443d803f497557ee \
  data/raw/route-a/open-eqa-v0.json | sha256sum -c -
```

### 3. 安装推理环境并下载模型

使用机房的 Python 3.11 和一套独立 venv。这里固定 PyTorch 2.9.1 的 CUDA 12.8 构建以支持 Blackwell，先实跑一条 GPU 命令确认本机驱动与 wheel 兼容。模型用 BF16，8B 约 17.5 GB，2B 约 4 GB，两版用同一 CUDA 后端。[PyTorch 历史版本](https://pytorch.org/get-started/previous-versions/) · [HF 下载命令](https://huggingface.co/docs/huggingface_hub/en/guides/cli)

如果机房已经有 `conda`，直接使用。下面只为缺少 `conda` 的 Linux x86_64 主机安装到个人目录。新终端需要时重新执行最后一条 `export`。[Miniforge 安装说明](https://github.com/conda-forge/miniforge#unix-like-platforms-macos-linux--wsl)

```bash
if ! command -v conda >/dev/null; then
  if [ ! -x "$HOME/c6-miniforge/bin/conda" ]; then
    test "$(uname -m)" = x86_64 &&
    curl -fL --retry 3 -o "$HOME/Miniforge3-Linux-x86_64.sh" \
      https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh &&
    bash "$HOME/Miniforge3-Linux-x86_64.sh" -b -p "$HOME/c6-miniforge"
  fi
  export PATH="$HOME/c6-miniforge/bin:$PATH"
fi
```

```bash
if command -v python3.11 >/dev/null; then
  python3.11 -m venv .venv-vl
else
  conda create -y -p "$PWD/runs/cuda-python" -c conda-forge python=3.11 &&
  runs/cuda-python/bin/python -m venv .venv-vl
fi
source .venv-vl/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.9.1 torchvision==0.24.1 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install transformers==4.57.3 'accelerate>=1.1,<2' 'Pillow>=10,<13'
python -c 'import torch; assert torch.cuda.is_available(); assert torch.cuda.is_bf16_supported(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name()); print((torch.ones(1, device="cuda") + 1).item())'
python -m unittest discover -s tests
```

先下 8B，成功跑通一题后再下 2B。下载中断时用原命令和原目录续传。目录名和后面命令一致。

```bash
REV8=$(curl -fsSL --retry 3 https://huggingface.co/api/models/Qwen/Qwen3-VL-8B-Instruct \
  | python -c 'import json,sys; print(json.load(sys.stdin)["sha"])')
test -n "$REV8" && hf download Qwen/Qwen3-VL-8B-Instruct --revision "$REV8" \
  --local-dir models/workstation-qwen3-vl-8b
mkdir -p runs/workstation-environment
printf '%s\n' "$REV8" > runs/workstation-environment/qwen3-vl-8b-revision.txt
git rev-parse HEAD > runs/workstation-environment/code-commit.txt
python -m pip freeze > runs/workstation-environment/pip-freeze.txt
nvidia-smi > runs/workstation-environment/nvidia-smi.txt
```

### 4. 将任务放到 tmux，先跑离线实验

执行 `tmux new -s c6`，在新会话中复制下面整段。若该会话已存在，用 `tmux attach -t c6` 回去。一个时间点跑一组。

```bash
cd "$HOME/work/c6-active-eqa"
source .venv-vl/bin/activate
c6run() (
  stage="$1"
  shift
  out="runs/workstation-$stage"
  mkdir -p "$out"
  printf 'running\n' > "$out/exit-code"
  set +e
  set -o pipefail
  python -u scripts/hm3d_workstation.py "$@" --run "$out" 2>&1 | tee -a "$out/console.log"
  code=$?
  printf '%s\n' "$code" > "$out/exit-code"
  exit "$code"
)
python scripts/hm3d_workstation.py reader --run runs/preflight --check-only
python scripts/hm3d_workstation.py replay --run runs/preflight --check-only
Q1=d2f68af9-ef54-48cd-8dc2-f2cfff48489b
Q2=72529064-198f-4cbc-800d-2e5a2476d5c3
c6run smoke8 reader --question-id "$Q1"
```

小测应写出 1 道题的两个结果。随后下载 2B，顺序跑完完整读图对照和选帧对照。

```bash
hf download Qwen/Qwen3-VL-2B-Instruct --revision 89644892e4d85e24eaac8bacfd4f463576704203 \
  --local-dir models/workstation-qwen3-vl-2b
c6run reader8 reader
c6run reader2 reader --model models/workstation-qwen3-vl-2b
c6run replay8 replay --max-frames 8
```

`reader8` 和 `reader2` 各 9 题，包含 9 张选好的证据图、5 张负对照、4 张起点对照。起点对照独立报告，核对画面后再决定能否计入无证据样本。`replay8` 共 2 题 × 3 条轨迹 × 3 种取图方式。先按内容给所有不同的帧分批打分，再比较固定 4 张、排序选 4 张、排序选 8 张。8 图显存不足时，新开结果目录跑 4 图。想试直接给全部 21 张时，留到主实验结束后，用另一个目录单独试 1 道题。

```bash
c6run replay4 replay --max-frames 4
# 可选，一题的三条轨迹分别测试一次全部 21 图
c6run replay21 replay --question-id "$Q1" --max-frames 21
```

按 **Ctrl+B 再按 D** 可离开 tmux。任务继续运行，返回时执行 `tmux attach -t c6`。

### 5. Habitat 验收后做导航对照

可以在另一个终端安装 Habitat 环境。以下安装路径与项目工作进程一致，GPU 上只在一个 tmux 会话里启动导航。

```bash
cd "$HOME/work/c6-active-eqa"
if [ -x "$HOME/c6-miniforge/bin/conda" ]; then
  export PATH="$HOME/c6-miniforge/bin:$PATH"
fi
conda create -y -p "$PWD/runs/habitat-env" --override-channels \
  -c conda-forge -c aihabitat python=3.9 habitat-sim=0.3.3 headless 'numpy<2'
runs/habitat-env/bin/python -c 'import habitat_sim; print(habitat_sim.__version__)'
runs/habitat-env/bin/python scripts/habitat_smoke.py \
  --scene data/raw/route-a/example/GLAQ4DNUx5U.basis.glb \
  --output runs/workstation-egl-smoke
source .venv-vl/bin/activate
python scripts/hm3d_workstation.py navigate --run runs/preflight --check-only
```

返回保留有 `c6run` 的 tmux 会话。先跑一套住宅各一题的小测。两题都写出四组结果，且剩余时间够按实测速度完成时，再跑 12 题。全批有独立目录，途中中断可以原命令续跑。

```bash
c6run nav-smoke navigate --max-frames 4 --question-id "$Q1" --question-id "$Q2"
c6run nav12 navigate --max-frames 4
```

四组共用起点和 8B 回答器。B1 用固定随机序列，`scan` 原地转三次覆盖四个方向。B2 和 B3 先扫四方向，再选择下一批 1–3 个动作，碰撞就重新判断，总共执行 20 步。B3 保留最多六条带来源的观察，相关笔记的帧可在同分时优先入选。每条轨迹都保留原始图，最终回答默认在这轮导航用 4 图。EGL 没能跑通时，直接导出已经完成的离线结果。[Habitat 无头安装](https://github.com/facebookresearch/habitat-sim#installation)

### 6. 监控、续跑和验收

开一个新的 Bash 终端，进入仓库，按正在跑的阶段修改 `stage`。按 Ctrl+C 退出监控不会影响 tmux 里的运行。

```bash
cd "$HOME/work/c6-active-eqa"
stage=replay8
out="runs/workstation-$stage"
tail -n 30 "$out/console.log"
find "$out" -mindepth 2 -maxdepth 2 -name result.json | wc -l
cat "$out/exit-code"
tail -n 30 -F "$out/console.log"
```

显存和温度可另开一个终端持续记录。

```bash
cd "$HOME/work/c6-active-eqa"
mkdir -p runs/workstation-environment
nvidia-smi --query-gpu=timestamp,name,memory.used,memory.total,utilization.gpu,temperature.gpu \
  --format=csv -l 5 | tee -a runs/workstation-environment/gpu-monitor.csv
```

每道题有完整的 `result.json` 后才会打印 `DONE`。退出码 `0` 表示该命令完成。中断时保留原目录，返回原 tmux 会话重跑同一条 `c6run`。如果会话已关，重建 tmux 并从第 4 节重新定义 `c6run`。已完成题显示 `SKIP`，未完成题会重新开始。换模型、改题目或改抽帧数时使用新阶段名。最晚在离开前 30 分钟停止新增任务，完成下列导出。

### 7. 导出并拷回结果

在机房导出已完成阶段。每份 CSV 包含答案、参考、引用帧、用时和显存。开放答案待人工复核，留档轨迹的 `selected_support` 与 `cited_support` 来自已有证据标注。新导航轨迹的引用需要打开对应 PNG 检查。

```bash
cd "$HOME/work/c6-active-eqa"
source .venv-vl/bin/activate
for stage in reader8 reader2 replay8 replay4 replay21 nav-smoke nav12; do
  out="runs/workstation-$stage"
  if find "$out" -mindepth 2 -maxdepth 2 -name result.json -print -quit 2>/dev/null | grep -q .; then
    python scripts/hm3d_workstation.py review --run "$out" | tee "$out/review-summary.txt"
  fi
done
```

打包各阶段的配置、原始输出、运行日志、CSV 和新拍到的 PNG。把输入开发包与结果包放在同一备份目录，方便从 CSV 找回留档图片。课程公开仓库可同步 README 和轻量汇总。

```bash
mkdir -p "$HOME/c6-return"
stamp=$(date +%Y%m%d-%H%M%S)
bundle="c6-workstation-results-$stamp.tar.gz"
tar -czf "$HOME/c6-return/$bundle" README.md runs/workstation-*
(
  cd "$HOME/c6-return" &&
  sha256sum "$bundle" > "$bundle.sha256" &&
  tar -tzf "$bundle" > "$bundle.files.txt"
)
```

最后在 **Mac** 收回机房压缩包并验 SHA-256。若用 U 盘，复制同名的三个文件后执行相同的检查。抽查 `review.csv` 和一张被引用的导航帧，再关闭机房会话。

```bash
LAB='your_user@lab_host'
mkdir -p "$HOME/c6-backup"
cd "$HOME/c6-backup"
scp "$LAB:~/c6-return/c6-workstation-results-*" .
for checksum in c6-workstation-results-*.tar.gz.sha256; do
  shasum -a 256 -c "$checksum" || break
done
```

## 场景、考题和评分

| 项目 | 配置 |
|---|---|
| 环境 | Habitat-Sim 加载 HM3D 住宅扫描。每步按相机位置和朝向渲染 960×540 的第一人称 RGB。|
| 题库 | 使用 OpenEQA 已发布的 HM3D 主动探索题。官方 JSON 中有 557 条 HM3D 问答，分属 63 个 episode history。保留原题、ID 和英文参考答案。|
| 模型 | 固定 Qwen3-VL-2B-Instruct，Mac 使用 MLX 4-bit。兼容目标包括 Windows RTX 3060 6 GB。正式对照固定同一模型、量化和后端。|
| 公平比较 | 各组用相同题目和起点。每道题最多 20 个环境动作，记录每步画面、最终选帧、模型调用和耗时。|
| 评分 | v1 采用本地匹配规则加开放答案语义复核，另逐条审核所引照片能否支持答案。官方 LLM-Match 与独立人评待完成。评分时使用的答案对行动模型隐藏。|

题库与场景按 `episode_history` 匹配。正式题单记录了实际使用的题目 ID、场景和起点，开发与测试按住宅隔离。[正式题单](data/hm3d_test_v1.json) · [数据验收与冻结](docs/HM3D_EPISODES.md) · [OpenEQA 数据说明](https://github.com/facebookresearch/open-eqa/blob/main/data/README.md)

## 实验组

| 组别 | v1 如何行动与回答 |
|---|---|
| B0 原地 | 只看出发点的一张照片，立即回答。|
| B1 随机走 | 固定种子，按同一条 20 步随机动作序列探索，最后看四张照片回答。|
| B2 问题引导 | 每步根据问题和当前画面选择动作，走满 20 步后看四张照片回答。|
| B3 引导加记忆 | 探索时记录观察内容及来源步号，行动和回答可读取观察笔记。|

主动组按第 0、7、13、20 步取四张照片。开发阶段另做了同一轨迹的选帧对照。早停策略待测。[选帧对照](logs/2026-11-30-hm3d-frame-selection.md) · [实验设计](docs/EXPERIMENT_DESIGN.md)

## 本机运行和协作

Mac 上已接通 Habitat-Sim 0.3.3、960×540 RGB 与本地 Qwen3-VL-2B-Instruct MLX 4-bit。环境与复现实验从 [Habitat 配置与实测](docs/HABITAT_MAC.md) 开始，批跑的校验见 [正式预检记录](logs/2026-11-30-hm3d-formal-preflight.md)。日常状态见 [项目进度](PROGRESS.md) 与 [计划](PLAN.md)。欢迎通过 issue 报告复现问题，或提交包含输入、输出和验证方法的 pull request。

早期 AI2-THOR 厨房原型验证了本地模型看图、记录动作和选帧。两道开发题的结果只属于该原型。[历史闭环](docs/CLOSED_LOOP_WALKTHROUGH.md) · [随机探索记录](docs/S05_RANDOM_PILOT.md)
