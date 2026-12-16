# Active Embodied Question Answering Under Tight Action Budgets

香港中文大学（深圳）MDS5110 自然语言处理课程项目 · Fall 2026 · Track C6

**课程结项版 · Active EQA v3.4**

Ruihe Cai · Shuaiyu Lin · Qijie Weng

[最终提交海报](report/poster.pdf) · [论文 PDF](report/main.pdf) · [论文 LaTeX](report/main.tex) · [四分钟讲稿](report/PITCH_4min.docx) · [正式评估](docs/HM3D_FORMAL_RESULTS_V3.md)

## 项目简介

如果智能体站在房门口，看不到炉灶，它要怎样回答「炉灶开着吗」？本项目研究主动具身问答（Active EQA）。智能体从给定位置出发，在 Habitat-Sim 的住宅场景里，根据问题决定去哪里看、如何核对证据、何时回答。每题最多 **20 个环境动作**，输入为 **960×540 第一人称 RGB、里程计和动作反馈**。评估使用 OpenEQA 问题与 HM3D-minival 场景；可达路线只用于离线验收起点。

## 系统方法

- **空间语义地图与前沿规划**。在 0.25 米栅格上记录走过的位置、障碍和与问题相关的观察。智能体用语义相关性与几何信息选择探索前沿，再通过 A* 规划移动。
- **Crop-and-Zoom 证据验证**。在相关画面上定位目标框，裁剪并放大局部，检查开关、物体状态等细节。最终回答可引用已观察画面。
- **双视角提前停止**。对高置信回答从后续视角继续验证，结合目标存在、条件满足和画面引用决定是否停止。未提前停止时，智能体用探索历史中的候选画面回答。

![Active EQA v3.4 系统架构](docs/figures/v34/fig0_architecture.png)

## 正式实验与结果

在 **2 套开发住宅、12 道开发题**上确定设置，在 **6 套测试住宅、59 道测试题、39 个起点**上进行冻结评估，共 **413 个回合**。各条件共享 Qwen3-VL-32B-Instruct-FP8，使用单张 NVIDIA L20 48 GB 和 vLLM。答案由独立的 DeepSeek-V3 按 OpenEQA 量表评分，30 条分层抽样的二元判定与人工评分一致 **29 条**。

| 条件 | LLM-Match | 答案准确率 | 平均动作 | 效率分 S |
| --- | ---: | ---: | ---: | ---: |
| B0 原地回答 | 11.9% | 10.2% | 0.0 | 11.9% |
| B1 随机探索（种子 17、42） | 53.8 ± 4.8% | 50.0% | 20.0 | 26.9% |
| B1 几何前沿 | 61.0% | 57.6% | 20.0 | 30.5% |
| B2 问题引导，无地图 | 61.4% | **61.0%** | 15.8 | 38.4% |
| B3 语义地图，启用早停 | 64.4% | 59.3% | **12.9** | **43.5%** |
| B3 语义地图，跑满 20 步 | **67.4%** | **61.0%** | 20.0 | 33.7% |

LLM-Match 衡量答案与参考答案的语义匹配程度。效率分 S 对每题的 LLM-Match 按环境动作数折扣后再取平均，公式为 `mean(M × (1 − A/40))`。

- **跑满 20 步的 B3** 比随机探索高 **13.6 个百分点 LLM-Match**（`p = 0.0008`）。相对几何前沿高 6.4 个百分点，未达统计显著（`p = 0.1194`）。
- **启用早停的 B3** 相比跑满 20 步，平均动作减少 **35.5%**，模型调用减少 **31.2%**，同时获得最高的效率分 **43.5%**。几何前沿用时平均 33.9 秒/题，启用早停的 B3 为 159.6 秒/题。
- **过早停止与视觉误读**仍影响结果。启用早停的 B3 有 16/59 题提前停止后答错。跑满 20 步的 B3 有 20/59 题按相关性代理指标归为看到证据但读错。关闭早停还会关闭依赖该开关的途中验证入口，因此表中比较反映两套配置的整体差异。

[分住宅和题型结果、配对统计与失败案例](docs/HM3D_FORMAL_RESULTS_V3.md)

## 本地演示与复现入口

从仓库根目录运行以下演示。它使用合成房间与模拟模型，生成评估报告、轨迹图和离线回放，无需 GPU、HM3D 或模型 API。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install Pillow matplotlib
python scripts/run_active_eqa.py demo --output runs/demo
```

演示报告位于 `runs/demo/eval/evaluation_report.md`，回放位于 `runs/demo/replay_dashboard.html`，轨迹图位于 `runs/demo/replays/`。

正式 HM3D 评估从 [统一 CLI](scripts/run_active_eqa.py) 进入，支持 `run`、`evaluate` 和 `replay`。复现实验需要自行取得获准使用的 HM3D 场景、OpenEQA 数据与模型权重，并部署推理和独立评分服务。公开仓库提供代码、冻结清单、正式结果汇总和图表。实验对应的代码提交为 [`59a47a8`](https://github.com/Charlie0768/c6-active-eqa/commit/59a47a813c81f261ed29b22636dd0beb99726ca8)。

| 入口 | 内容 |
| --- | --- |
| [开发计划](data/hm3d_episode_plan.json) · [冻结测试清单](data/hm3d_test_v1.json) | 数据划分、测试题和起点 |
| [HM3D 场景与起点](docs/HM3D_EPISODES.md) | 数据准备、可达性与起点登记 |
| [智能体与策略](src/active_eqa/agent) · [地图](src/active_eqa/mapping) · [评估](src/active_eqa/evaluation) | 系统实现 |
| [正式图表](docs/figures/v34) · [课程论文资料](report) | 结项材料 |

## 版本记录

- [v1 基线记录](https://github.com/Charlie0768/c6-active-eqa/tree/e10998ed8db18c02bedbc2e7cafba6495934d747)保存了 Qwen3-VL-2B 和 59 题四组基线。
- [v2 工作站记录](https://github.com/Charlie0768/c6-active-eqa/tree/1363d4cc6032db5edce6fc8490509c1b42056115)保存了工作站部署、配对试跑与复现记录。
- **v3.4** 为课程最终版，包含 32B 正式评估、论文、最终提交海报和答辩讲稿。

课程与数据来源见 [课程项目说明](https://nlp-course-cuhksz.github.io/final-project.html)、[OpenEQA](https://github.com/facebookresearch/open-eqa) 和 [Habitat-Matterport 3D Research Dataset](https://github.com/matterport/habitat-matterport-3dresearch)。
