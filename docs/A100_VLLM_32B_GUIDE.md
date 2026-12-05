# 单卡 A100/H20 + vLLM + Qwen3-VL-32B 完整上机指南（v2.1）

本指南对应 **C6 Active EQA v2.1**，在严格遵守课程要求（**1 GPU、20 步动作预算、五组同模型、冻结 59 题测试集、独立 LLM-Match 评委、多种子随机基线**）的前提下，使用 **vLLM + Qwen3-VL-32B-Instruct (BF16)** 获得大幅提分与 50–100 倍加速。

## v2.1 核心提分升级
1. **消除 `Conv3d` 慢核 & 恢复全分辨率**：走本地 `vLLM` OpenAI 接口直接送入完整 `960×540` 原图（替代原先降采样至 `640×360` 且单图耗时 11.6s 的路径）。
2. **2D BBox 目标存在性门控 + 高清 Crop & Zoom**：验证阶段先定位目标 `[x1, y1, x2, y2]`，从 `960×540` 原图自动裁切外扩 22% 的局部特写进行二阶段精读；防止无目标幻觉早停，同时解决远处/小目标“看到了却答错”。
3. **修复全景扫描后 `micro_focus` 遗漏**：第 3 步看到远处疑似目标时自动转向并凑近 1–2 步再验证。
4. **B3 视觉前沿选择（Visual Frontier）**：不再让模型仅凭文本 `(x, z)` 网格猜方向，而是把语义地图候选前沿对应的历史实拍入口图发给 VLM 选门洞/房间，再由 2D 占据栅格 A\* 确定性避障寻路。
5. **公平共享 6 帧终局批量重排 + 多种子 B1**：B1/B2/B3 终局统一用专用批量打分器重排并输入 6 帧；`B1_random` 默认跑 3 个随机种子（`17 42 99`）并自动报告 `均值 ± 标准差`。

---

## 第一阶段：AutoDL 无卡模式准备环境与权重（约 ¥0.1/小时）

1. 在 AutoDL 租用 **1× A100 80GB**（或 **A800 80GB / H20 96GB**），**数据盘扩到 150 GB**（镜像选 `PyTorch 2.5+ / Ubuntu 22.04 / Python 3.11`）。
2. 首次开机后先关机，切到 **“无卡模式开机”**，省下下载与装环境的 GPU 费用。
3. 上传本仓库代码和 HM3D 场景包（`c6-hm3d-route-a.tar.gz`，约 300 MB）到 `/root/autodl-tmp/c6-active-eqa/` 并解包：

```bash
cd /root/autodl-tmp/c6-active-eqa
tar -xzf /root/autodl-tmp/c6-hm3d-route-a.tar.gz
```

4. 安装 Habitat-Sim 0.3.3 独立环境（按项目标准路径）：

```bash
conda create -y -p "$PWD/runs/habitat-env" --override-channels \
  -c conda-forge -c aihabitat python=3.9 habitat-sim=0.3.3 headless 'numpy<2'
```

5. 在主 Python 环境中安装 `vllm` 和 `Pillow`：

```bash
pip install -U vllm Pillow modelscope
```

6. 用 **ModelScope（魔搭，国内满速）** 下载 `Qwen3-VL-32B-Instruct`（BF16 约 65 GB）：

```bash
mkdir -p models
modelscope download --model Qwen/Qwen3-VL-32B-Instruct --local_dir models/Qwen3-VL-32B-Instruct
```

*(或使用 Hugging Face 国内镜像：`HF_ENDPOINT=https://hf-mirror.com hf download Qwen/Qwen3-VL-32B-Instruct --local-dir models/Qwen3-VL-32B-Instruct`)*

---

## 第二阶段：切回有卡模式，先验 EGL 再一键全量开跑（约 1–2 小时）

1. 关机后正常 **有卡开机**，进入 `tmux`（防止 SSH 断线中断）：

```bash
tmux new -s c6-a100
cd /root/autodl-tmp/c6-active-eqa
```

2. **前 5 分钟先验无头 Habitat EGL**（确保容器支持离屏渲染）：

```bash
runs/habitat-env/bin/python scripts/habitat_smoke.py \
  --scene data/raw/route-a/example/GLAQ4DNUx5U.basis.glb \
  --output runs/egl-smoke-check
```

若报错 EGL/Display，优先尝试 `EGL_PLATFORM=surfaceless` 或换带完整 NVIDIA 图形驱动的官方基础镜像。

3. **配置独立 LLM-Match 评委并一键启动全流程**（推荐用独立外部 API 当评委，如 DashScope `qwen-max` 或 OpenAI `gpt-4o-mini`，严格满足 Playbook 的 Independent Checker 要求）：

```bash
export MODEL_PATH="models/Qwen3-VL-32B-Instruct"
export MAX_FRAMES=6
export RANDOM_SEEDS="17 42 99"

# 独立 LLM-Match 评委（请替换为你的真实 API Key；若暂不用 API 可设 JUDGE_BACKEND=none 后再离线重评）
export JUDGE_BACKEND="openai"
export JUDGE_MODEL="qwen-max"
export JUDGE_API_BASE="https://dashscope.aliyuncs.com/compatible-mode/v1"
export JUDGE_API_KEY="sk-your-key-here"

bash scripts/a100_vllm_32b_run.sh
```

脚本会自动顺序完成：
- `[0/6]` 单元测试 + Habitat EGL 冒烟校验；
- 拉起单卡 `vLLM` 服务（开启 `--enable-prefix-caching`，支持单次最多 8 张高清原图）；
- `[1/6]` 12 题开发集全 5 组（含 `B1_random` 三随机种子）；
- `[2/6]` 开发集评测 + 共形早停阈值校准 $\tau^*$；
- `[3/6]` 59 题冻结测试集全 5 组（锁定 $\tau^*$、6 帧终答、BBox Crop & Zoom、B3 视觉前沿）；
- `[4/6]` 消融 A：`B3_semantic_map --no-early-stop`；
- `[5/6]` 消融 B：`B3_semantic_map --no-crop-zoom`；
- `[6/6]` OpenEQA LLM-Match 评测 + 30 题人工抽审 CSV + 俯视与第一人称 PNG/HTML 回放。

*(任何步骤中断后，直接用相同的 `OUT_ROOT` 重新执行即可断点续跑，已完成的回合会自动 `[SKIP]`。)*

---

## 第三阶段：打包拷回与数据合规清理

1. 跑完后可再次切回 **无卡模式** 打包下载结果（轻量交付包 + 完整备份）：

```bash
OUT_ROOT="runs/v21-qwen3vl32b-XXXXXXXX"   # 改为你的实际输出目录
tar -czf /root/autodl-tmp/c6-v21-results.tar.gz "$OUT_ROOT"
```

2. 下载 `/root/autodl-tmp/c6-v21-results.tar.gz` 到本地并检查其中的：
   - `test59-5cond/eval/evaluation_report.md`（主对照表、失败三分法表、配对胜负表）
   - `test59-5cond/eval/human_audit_sample.csv`（30 题分层人工抽审表）
   - `test59-5cond/replays/replay_dashboard.html`（离线交互式俯视+第一人称回放面板）
3. **合规清理**：确认本地解压校验无误后，立即删除云端 `data/raw/route-a/` 并**销毁 AutoDL 实例**，确保 HM3D 场景文件不留存在外部云盘。
