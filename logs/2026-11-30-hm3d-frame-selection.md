# 2026-11-30 · 同轨迹四图选帧对照

本轮复用两套开发住宅的两道题。对 B1、B2、B3 各两条已有轨迹，比较等距选帧与按画面变化选帧。候选规则固定首帧，用 BOX 缩采样生成 16×16 RGB 缩略图。每轮挑出与已选帧的最小像素差最大的剩余帧，并列取较早的一帧。四张照片按拍摄顺序送入模型。选帧过程只读轨迹中的 RGB，人工证据标注在独立的离线评分环节读取。

保留同一条导航轨迹、四图上限、模型权重、推理实现、生成参数及逐字相同的最终提示词。两道 B3 题进入最终提示词的各一条笔记都来自第 0 步，逐一验证来源图片号与哈希在两种选法中一致。复用已保存的等距选帧答案，重新推理 6 条四图输入有变化的结果。两条 B0 均复用首帧及原回答。

| 指标 | 等距 | 按画面变化 |
| --- | ---: | ---: |
| 拍到证据的轨迹中，最终输入保留证据 | 4/6 | 6/6 |
| 答案正确 | 2/8 | 2/8 |
| 引用图片足以支持参考答案 | 2/8 | 3/8 |
| 答对且引用充分 | 2/8 | 2/8 |

- 书桌题 B3，新选了第 2 步的桌面。模型从 `unknown` 改答 `yes` 并引用该帧，参考答案为 `no`。B1、B2 仍答对且引用充分。
- 狗笼题 B2，新选了第 19 步的楼梯下狗笼，仍答 `unknown`。B1、B3 原来和本轮都保留了狗笼，也都答 `unknown`。

32 项测试通过。对照报告复核了原批次哈希、推理版本、逐条提示词、步数、B3 笔记和来源照片。两道开发题说明选帧损失可以减少，正式选帧配置仍待冻结。全程使用本地模型，费用为 ¥0。下一步接通 59 题冻结清单的执行与离线预检入口。

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv-vl/bin/python -u scripts/hm3d_frame_selection.py \
  --batch runs/hm3d-b3-final-20261130/batch-results.json \
  --output runs/hm3d-b3-final-20261130/diverse-frame-batch.json

.venv-vl/bin/python scripts/hm3d_score.py \
  --batch runs/hm3d-b3-final-20261130/diverse-frame-batch.json \
  --evidence data/hm3d_b3_development_evidence.json \
  --output runs/hm3d-b3-final-20261130/diverse-frame-scores.json
```

原始等距条件评分保存在同一目录的 `offline-scores.json`。重复运行时请使用新的输出文件名。
