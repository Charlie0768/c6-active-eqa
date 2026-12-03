# Active EQA v2 机房操作手册（Linux + RTX 5090）

适用分支：`v2-active-eqa`。目标：在 Linux 单卡 RTX 5090 D v2 24 GB 上完成开发集校准、59 题五组正式对照、早停消融、LLM-Match 评测与回放。

> 本文只描述机房操作。代码上传 GitHub 已在本机完成，机房不需要再上传代码。

## 0. 前置检查清单

- [ ] 代码：能访问 GitHub，或已带 `c6-active-eqa-v2.zip`
- [ ] HM3D 资产：`data/raw/route-a/` 已单独拷入（不在 Git 仓库内）
- [ ] 模型：`Qwen/Qwen3-VL-8B-Instruct` 已下载到 `models/workstation-qwen3-vl-8b`
- [ ] 驱动：NVIDIA 驱动支持 CUDA 12.8+（RTX 5090 为 Blackwell）
- [ ] 磁盘：模型约 16 GB + Habitat 环境 + `runs/` 输出，预留 40 GB 以上

## 1. 获取代码

仓库为私有，需要认证。

在线（推荐）：

```bash
gh auth login
gh repo clone Charlie0768/c6-active-eqa c6-active-eqa-v2 -- --branch v2-active-eqa
cd c6-active-eqa-v2
```

或 git + PAT：

```bash
git clone -b v2-active-eqa https://<你的PAT>@github.com/Charlie0768/c6-active-eqa.git c6-active-eqa-v2
cd c6-active-eqa-v2
```

离线：把 `c6-active-eqa-v2.zip` 拷到机房后解压。

```bash
unzip c6-active-eqa-v2.zip -d c6-active-eqa-v2
cd c6-active-eqa-v2
```

## 2. 单独拷入 HM3D 资产

`data/raw/` 被 `.gitignore` 排除，必须从 Mac 或移动盘单独带过去：

- `data/raw/route-a/open-eqa-v0.json`（参考答案）
- `data/raw/route-a/example/GLAQ4DNUx5U.basis.glb` + `.navmesh`
- `data/hm3d_episode_plan.json` 中所有 `basis_glb` / `navmesh` 指向的文件

查看需要哪些文件：

```bash
python - <<'PY'
import json
plan = json.load(open('data/hm3d_episode_plan.json'))
for scene in plan['scenes']:
    print(scene['basis_glb'])
    print(scene['navmesh'])
PY
```

缺失参考答案时，`--references` 会指向不存在的文件，评测会缺少参考答案。

## 3. 建两个 Python 环境

### 3.1 主环境：Agent + VLM

```bash
python3 -m venv .venv-v2
source .venv-v2/bin/activate
pip install -U pip
# RTX 5090 是 Blackwell，必须用 CUDA 12.8+ 的 torch（cu128）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install "transformers>=4.57" accelerate pillow numpy matplotlib huggingface_hub
```

### 3.2 Habitat 环境：单独隔离

默认路径为 `runs/habitat-env`，与 `scripts/run_active_eqa.py --habitat-python` 默认值一致。

```bash
python3 -m venv runs/habitat-env
runs/habitat-env/bin/pip install -U pip
runs/habitat-env/bin/pip install habitat-sim magnum numpy Pillow
```

若 pip 安装 `habitat-sim` 失败，改用 conda，并把环境路径传给 `--habitat-python`：

```bash
conda create -n habitat python=3.11 -y
conda activate habitat
conda install -c aihabitat -c conda-forge habitat-sim headless -y
which python   # 例如 /opt/conda/envs/habitat/bin/python
```

## 4. 下载模型

```bash
export HF_HOME=.cache/huggingface
hf download Qwen/Qwen3-VL-8B-Instruct --local-dir models/workstation-qwen3-vl-8b
# 旧版 CLI：huggingface-cli download Qwen/Qwen3-VL-8B-Instruct --local-dir models/workstation-qwen3-vl-8b
```

`CudaQwenVLBackend` 使用 `local_files_only=True`，模型必须完整下载后才能跑。

## 5. 冒烟检查

```bash
# 合成环境 demo，不需要 Habitat 和 GPU
python scripts/run_active_eqa.py demo --output runs/demo-v2

# v2 单测
python -m unittest tests.test_active_eqa_v2 -v

# GPU 与 CUDA 版本
python -c "import torch; print(torch.cuda.get_device_name(0), torch.version.cuda)"

# Habitat worker 能否导入
runs/habitat-env/bin/python -c "import habitat_sim, magnum; print('habitat ok')"
```

## 6. 先跑 12 题开发集

```bash
export MODEL_DIR=models/workstation-qwen3-vl-8b
export HABITAT_PY=runs/habitat-env/bin/python   # 或 conda 环境的 python 路径

python scripts/run_active_eqa.py run \
  --split development --run runs/dev-5cond \
  --backend cuda --model "$MODEL_DIR" \
  --habitat-python "$HABITAT_PY"

python scripts/run_active_eqa.py evaluate --run runs/dev-5cond --judge-backend none
```

先确认 Habitat 能启动、`runs/dev-5cond/batch_results.json` 有 12 题 × 5 条件，再继续。

## 7. 校准早停阈值

```bash
python scripts/run_active_eqa.py calibrate \
  --eval-json runs/dev-5cond/eval/evaluation.json \
  --condition B3_semantic_map --alpha 0.15 \
  --output runs/calibrated_tau.json
```

## 8. 跑完整流程

```bash
export MODEL_DIR=models/workstation-qwen3-vl-8b
export HABITAT_PY=runs/habitat-env/bin/python
export BACKEND=cuda
export JUDGE_BACKEND=none      # 正式 LLM-Match 改为 vllm 或 openai
bash scripts/workstation_v2_run.sh
```

脚本依次执行：

1. 全部单测
2. 12 题开发集五条件
3. 开发集校准 `tau*`
4. 59 题正式五条件
5. `B3_semantic_map` 关闭早停的消融
6. OpenEQA LLM-Match 评测 + 失败分桶 + 人工抽查 CSV
7. 俯视/第一人称 PNG 与离线 HTML 回放

产物默认在 `runs/v2-formal-<日期>/`。

## 9. 常用开关

```bash
# 用 vLLM 服务推理（先在 :8000 起服务）
vllm serve models/workstation-qwen3-vl-8b --port 8000
export BACKEND=vllm
export API_BASE=http://127.0.0.1:8000/v1

# 正式 LLM-Match 评审
export JUDGE_BACKEND=vllm
export JUDGE_MODEL=models/workstation-qwen3-vl-8b

# 降延迟
--max-frames 2            # 答案调用从 4 图降到 2 图
--no-micro-focus          # 关闭局部微聚焦
--max-pixels 640 360      # 降低输入分辨率
```

## 10. 注意事项

- `--references` 默认 `data/raw/route-a/open-eqa-v0.json`，必须存在。
- `--backend cuda` 为本地 BF16 推理，需要完整模型目录。
- `JUDGE_BACKEND=none` 时 LLM-Match 走规则兜底；正式分数建议用 `vllm` 或 `openai`。
- 旧 v1 测试含 `import fcntl`，Windows 会失败，Linux 正常；完整测试请在机房跑。
- `runs/`、`logs/`、`data/raw/`、`models/` 均被 Git 忽略，实验产物不会自动进仓库。
