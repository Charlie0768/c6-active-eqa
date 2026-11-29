# 2026-11-29 · 三题 B0/B1/B2 同起点轨迹

## 本轮目标

用户要求继续真实轨迹对照。选本机住宅 `GLAQ4DNUx5U` 的沙发形状、多色椅形状、餐厨能否交谈三题，分别记录拍到证据、选四图后仍有证据、答对且引对。参考依次为 C 形、圆形、能。证据标准是看清目标整体轮廓，或看清餐桌与厨房的连通关系。局部、相邻墙面和仅看见其他家具均标为不充分。

B0 使用共享的起始 RGB。B1 使用 seed 17，在前进 0.25 米、左转 90°、右转 90° 三动作中独立均匀采样，三个问题共用这条与题目无关的随机轨迹。B2 为三题分别运行现有默认 v2。所有主动轨迹都执行了 20 次动作，碰撞也计入。四条轨迹的起始位姿及 RGB 哈希完全相同。这个起点来自本机 Habitat 导航网格采样。

回答阶段独立重放九组输入，全部使用同一个 Qwen3-VL-2B-Instruct MLX 4-bit 权重和上轮可变图数的同一句提示词。B0 看第 0 步。B1、B2 看第 0、7、13、20 步。打分使用这次重放的输出。证据标注和参考答案在离线打分时才使用。

## 结果

| 组别 | 轨迹含充分证据 | 选图后含充分证据 | 答案正确 | 答对且引对 | JSON 协议有效 |
| --- | ---: | ---: | ---: | ---: | ---: |
| B0 | 0/3 | 0/3 | 1/3 | 0/3 | 3/3 |
| B1 | 0/3 | 0/3 | 0/3 | 0/3 | 2/3 |
| B2 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 |

本轮没有拍到充分证据的轨迹，所以以「已拍到证据」为分母的选帧保留率没有可比较样本。B0 对餐厨题回答 `yes`，与参考一致，却引用了起点墙面，因此联合指标仍为 0。B1 和 B2 的沙发题都回答 `couch`，没有回答形状。B2 三次格式失败分别为数组图号、纯文本拒答、带数组图号的 `no`。

| 实际轨迹 | 碰撞数 | 最远离起点 |
| --- | ---: | ---: |
| B1，共用随机轨迹 | 6 | 0.479 米 |
| B2，沙发 | 5 | 1.319 米 |
| B2，多色椅 | 7 | 0.479 米 |
| B2，餐厨 | 2 | 0.479 米 |

多色椅题 B2 第 7 至 18 步重复了四次右转、左转、向原方向前进并碰撞。沙发题 B2 走得更远，保留下来的仍是局部。餐厨题 B2 没离开窗墙和客厅入口附近。该试验仅覆盖一套住宅、同一工程起点和一个随机种子。

## 核对与复现

逐帧目检四条轨迹共 84 张记录，核对所有图像 SHA-256、九条回答与人工标注。评分程序也验证了无证据、丢失证据、联合帧证据和正确引用四种边界。18 项项目测试通过。父提交为 `721f31f`，本次运行费用为 ¥0。

轨迹、逐帧缩略图、`predictions.json` 和 `scored.json` 均保存在 `runs/2026-11-29-hm3d-trajectory-pilot/`。绑定轨迹哈希和原始回答的审核标注见 [标注清单](../data/hm3d_trajectory_pilot_annotations.json)。

用 `habitat_paired_pilot.py render --policy matched_uniform --seed 17` 渲染 B1，再用 `run_b2_habitat.py` 的默认导航配置执行三题。对现有轨迹可用以下命令重读并评分。若重渲染改变了图像哈希，需重新核对人工标注。

```bash
pilot=runs/2026-11-29-hm3d-trajectory-pilot
HF_HUB_OFFLINE=1 .venv-vl/bin/python scripts/hm3d_trajectory_pilot.py answer \
  --b1 "$pilot/b1" --b2 "$pilot/b2-couch" "$pilot/b2-chair" "$pilot/b2-dining" \
  --output "$pilot/predictions-reproduction.json"
.venv-vl/bin/python scripts/hm3d_trajectory_pilot.py score \
  --predictions "$pilot/predictions-reproduction.json" \
  --annotations data/hm3d_trajectory_pilot_annotations.json \
  --output "$pilot/scored-reproduction.json"
```

## 下一步

优先复跑多色椅题，固定起点、预算和模型，只开启 B2 已有的碰撞后防反转规则。比较重复碰撞次数、位移和是否拍到足以判定椅子形状的画面。
