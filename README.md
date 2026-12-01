# OpenEQA · 在住宅里找证据再回答

本项目研究一个问题：在同样的 20 步预算内，Qwen3-VL 能否根据问题决定往哪里走，更快看到足以回答的证据？正式实验采用课程 C6 的路线 A。[课程要求](https://nlp-course-cuhksz.github.io/final-project.html)

## 场景、考题和评分

| 项目 | 配置 |
|---|---|
| 环境 | Habitat-Sim 加载 HM3D 住宅扫描。每步按相机位置和朝向渲染 960×540 的第一人称 RGB。|
| 题库 | 使用 OpenEQA 已发布的 HM3D 主动探索题。官方 JSON 中有 557 条 HM3D 问答，分属 63 个 episode history。保留原题、ID 和英文参考答案。|
| 模型 | 固定 Qwen3-VL-2B-Instruct，Mac 使用 MLX 4-bit。兼容目标包括 Windows RTX 3060 6 GB。正式对照固定同一模型、量化和后端。|
| 公平比较 | 各组用相同题目和起点。每道题最多 20 个环境动作，记录每步画面、最终选帧、模型调用和耗时。|
| 评分计划 | 使用 OpenEQA LLM-Match 对开放回答和官方参考答案做语义评分，人工抽查评分并查看证据帧。另报平均动作数、失败原因。评分用的答案对行动模型隐藏。|

题库与场景需要匹配。每条题目的 episode_history 标识对应的住宅；同样的问题放到另一间房会失去原答案的依据。正式结果将公布实际使用的题目 ID、场景、起点、评分器和预算。[OpenEQA 数据说明](https://github.com/facebookresearch/open-eqa/blob/main/data/README.md)

## 实验组

| 组别 | 模型能看什么、何时回答 |
|---|---|
| 起始视角 | 只看出发点的一张照片，立即回答。|
| 随机探索 | 固定种子走动，在预算内收集画面，最后选帧回答。|
| 问题引导 | 根据问题和当前画面找线索，证据充分时回答。|
| 引导加记忆 | 额外记录看到了什么、在哪一步看到，供后续行动和回答使用。|

相同轨迹上比较等距抽帧与按画面变化选帧。相同策略下比较早停与走满预算。实验组的候选设计和成本见 [实验设计](docs/EXPERIMENT_DESIGN.md)。

## 当前实测与开发边界

Mac 上已接通 Habitat-Sim 0.3.3、960×540 RGB 与本地 Qwen3-VL-2B-Instruct MLX 4-bit。单道官方题的 B0 起始视角、B1 20 步随机探索，以及每步由模型建议动作的 B2 都已实际运行。B2 记录模型原文、解析结果、执行动作、碰撞、21 张画面和最终四图回答。动作解析兼容常见 JSON 包装并只执行白名单动作；连续转向和碰撞有记录在案的控制规则。[B2 脚本](scripts/run_b2_habitat.py) · [逐步运行审计](logs/2026-11-17-b2-strategy-parser-v2.md)

目前按住宅隔离开发集和测试集。首版正式测试清单冻结了 6 套住宅的 59 道 OpenEQA 原题、对应起点和场景哈希。60 道首选验收后有 56 道通过，另用 3 道通过验收的同住宅备用题补位。剩下 1 道灯光题的指代和光色无法确认，已排除。[测试清单](data/hm3d_test_v1.json) · [数据验收与冻结](docs/HM3D_EPISODES.md)

正式测试已完成 59 道题的四组批跑及离线复核。这批题中，随机组答对 10/59 题，其中 9 题有充分的引用画面。报告列出了其它组的结果、耗时和失败案例。跨设备验收待完成。[正式结果报告](docs/HM3D_FORMAL_RESULTS.md) · [评分实测和复现命令](logs/2026-11-30-hm3d-offline-score.md)

## 本机运行和协作

从 [Habitat 配置与实测](docs/HABITAT_MAC.md) 开始。[模型选型与三台设备复测](docs/MODEL_SIZE_PROBE.md) 记录了在同一套 HM3D 住宅上用 OpenEQA 原题比较 2B 与 4B 的方法。当前任务见 [项目进度](PROGRESS.md)，月度安排见 [计划](PLAN.md)。欢迎通过 issue 报告环境与复现问题，或提交包含输入、输出和验证方法的 pull request。

早期 AI2-THOR 厨房原型验证了本地模型看图、记录动作和选帧。两道开发题的结果只属于该原型。[历史闭环](docs/CLOSED_LOOP_WALKTHROUGH.md) · [随机探索记录](docs/S05_RANDOM_PILOT.md)
