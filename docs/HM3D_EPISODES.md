# C6 · HM3D 住宅、题目与起点清单

完整清单在 [hm3d_episode_plan.json](../data/hm3d_episode_plan.json)。每道题有 OpenEQA ID、题干、题型、住宅、划分、首选或备用状态和起点引用。坐标、朝向、校验哈希和场景文件路径也在同一文件内。

## 划分

| 划分 | 住宅 ID | 场景包状态 | 匹配题数 | 首选 | 备用 |
| --- | --- | --- | ---: | ---: | ---: |
| 开发 | `GLAQ4DNUx5U` | 本机已验证 | 11 | 8 | 3 |
| 开发 | `tQ5s4ShP627` | 本机已验证 | 6 | 4 | 2 |
| 测试 | `HaxA7YrQdEC` | 本机已验证 | 8 | 8 | 0 |
| 测试 | `wcojb4TFT35` | 本机已验证 | 13 | 10 | 3 |
| 测试 | `SUHsP6z2gcJ` | 本机已验证 | 13 | 10 | 3 |
| 测试 | `rsggHU7g7dh` | 本机已验证 | 14 | 11 | 3 |
| 测试 | `y9hTuugGdiq` | 本机已验证 | 14 | 11 | 3 |
| 测试 | `Qpor2mEya8F` | 本机已验证 | 12 | 10 | 2 |
| 总计 | 8 套 | 8 套本机 | 91 | 72 | 19 |

历史试过的住宅整体划为开发。额外取题数最少的匹配住宅 `tQ5s4ShP627` 作为第二套开发住宅，这样其他六套仍有 74 道测试候选。本机 8 道首选保留前面实验的题型。其余住宅按公开的 category 轮流各取一道，同一题型按 question ID 字典序，达到该住宅配额后停止。选择时使用题目元数据，答题结果和参考答案仅用于独立评估。备用题随住宅留在同一划分。测试候选需在冻结前完成场景和起点验收。 [OpenEQA 数据说明](https://github.com/facebookresearch/open-eqa/blob/main/data/README.md#hm3d) · [Habitat 官方 minival 场景清单](https://github.com/facebookresearch/habitat-sim/blob/main/DATASETS.md#loading-semantics-for-hm3d)

## 首选开发题

| 住宅 | 题目 | 起点 |
| --- | --- | --- |
| 本机 | 客厅沙发形状 | `seed17_smoke` |
| 本机 | 客厅多色椅形状 | `seed17_smoke` |
| 本机 | 怎样晾干毛巾 | `bathroom_turn`，实测左转一次 |
| 本机 | 水瓶在哪里 | `seed17_smoke` |
| 本机 | 黑椅旁边的黑色物体 | `study_turn`，实测左转一次 |
| 本机 | 书桌是否整洁 | `study_turn`，实测左转一次 |
| 本机 | 从餐厅能否与厨房里的人交谈 | `dining_turn`，实测右转一次 |
| 本机 | 洗衣机上面是什么 | `seed17_smoke` |
| `tQ5s4ShP627` | 用什么擦洗手台上的洒漏物 | 同层开发起点，3 步路线，参考第 3 帧 |
| `tQ5s4ShP627` | 毛巾挂在哪，洗完不用走出淋浴间就能拿到 | 同层开发起点，3 步路线，参考第 3 帧 |
| `tQ5s4ShP627` | 狗晚上睡在哪里 | 同层开发起点，4 步路线，参考第 1 帧 |
| `tQ5s4ShP627` | 第一间卧室电视旁画中的卡通角色 | 同层开发起点，4 步路线，参考第 4 帧 |

本机共有 4 个已登记的坐标和四元数，导航网格均确认可走。三个新起点已经用 Habitat-Sim 0.3.3 和当前 960×540 配置重放实际转向，四道对应的开发题都有可核对的转向后证据帧。`seed17_smoke` 用于复现既有工程轨迹，这个起点对其他四道首选题的取证距离仍待核。检查图片位于 `runs/2026-11-29-hm3d-episode-plan/`。

## 资产和起点验收

2026-11-30 从已开通学术访问的 Matterport 账号下载 Habitat 版 minival 场景包，共 408,944,640 字节。导入清单匹配的 7 套住宅，逐套核对 `.basis.glb`、`.basis.navmesh` 与哈希，并在 Habitat 中实测 960×540 渲染、移动和复位。运行日志在 `runs/2026-11-30-hm3d-minival/`。 [官方包清单](https://github.com/matterport/habitat-matterport-3dresearch#-downloading-hm3d-v02)

新增住宅的 80 道题都在各自 navmesh 的最大连通分量生成了可复现候选，坐标和朝向已填入清单，每个坐标都用同一种子再采样一次核对。第二套开发住宅已确认楼层间的导航网格不连通，4 道首选题已改用人工选择的同层起点。原候选保留在 `seeded_candidate_review`。参考路线、帧编号及哈希在 `offline_evidence_route`，仅供离线检查。这些短路线适合开发调试，正式测试起点仍待逐题验收。[逐题验收和重放命令](../logs/2026-11-30-hm3d-dev-reachability.md)

重新导入时可从项目根目录执行以下命令。

```bash
runs/habitat-env/bin/python scripts/register_hm3d_minival.py --archive "$HOME/Downloads/hm3d-minival-habitat-v0.2.tar"
```

OpenEQA 公布的历史位姿链接显示过期，本地 `states.tgz` 是 HTML。若能恢复官方位姿，按场景和题目登记来源与首帧。若采用课程允许的自定义起点，逐题离线核查候选起点能否在 20 步内拍到足以判题的证据，然后冻结位置、朝向、首帧和所用场景版本。B0–B3 共用当题起点。开发调试放在开发住宅，正式测试在冻结后开始。起点和人工证据记录用于环境初始化及离线验收，模型输入沿用 RGB、题干和各策略定义的观察。 [OpenEQA 历史位姿说明](https://github.com/facebookresearch/open-eqa/blob/main/data/README.md#hm3d)

## 多连通区验收规则

本项目的自定义起点采用 `hm3d-starts-v1`。导航连通区是 Habitat 在当前导航网格中能够连续移动的一组位置。一栋房子可能按楼层或障碍被拆成多个区。

1. **生成候选。** 逐住宅校对 navmesh 哈希，用住宅 ID、区编号和协议版本派生固定种子。每区抽取 256 次，在有效样本中保留首个点，再依次选距已保留点集合最远的点。每 4 m² 取约 1 个位置，每区至少 4 个、最多 24 个。每个位置登记 0°、90°、180°、270°。候选生成只读场景资产记录。
2. **找证据并试走。** 逐题按公开题干和参考答案离线确认 RGB 证据视角。优先从该视角所在区的候选试走，按到视角的导航距离由近到远，再按位置编号和朝向排序。20 次前进最多移动约 5 米，到某个视角的导航距离超过 5 米时可改查同一区的其他证据视角。距离只用于安排试走顺序。验收以 Habitat 实际执行的 `MoveAhead`、`RotateLeft`、`RotateRight` 为准，失败动作计入 20 步。
3. **逐题登记。** 首帧须缺少充分证据，随后至少一帧须支持答案。接受按顺序找到的第一个通过起点，复位后验证各步位姿与碰撞标记。登记协议版本、候选编号、场景和首帧哈希、参考动作与证据帧。找不到充分证据或有效路线时保留待验收原因。同住宅备用题按清单顺序接受相同检查，使用备用题时记录替换。冻结前汇报缺额。
4. **用于评估。** B0–B3 共用冻结位姿。测试答案、人工路线和取证图只保留在离线验收资料中。根据本规则所得结果适用于项目定义的可取证题集。保留每题参考路线长度，方便说明首帧以外的取证难度。

从项目根目录生成候选，再用已登记的开发路线复验。

```bash
runs/habitat-env/bin/python scripts/sample_hm3d_start_candidates.py --output runs/hm3d-start-candidates.json
runs/habitat-env/bin/python scripts/replay_hm3d_evidence_routes.py \
  --scene tQ5s4ShP627 --candidates runs/hm3d-start-candidates.json \
  --routes data/hm3d_start_protocol_dev_routes.json --output runs/hm3d-start-protocol-dev
```

`--routes` 读取数组，每行包含 `question_id`、`island`、从零开始的 `position_index`、`heading_deg` 和 `actions`。逐题改试其他候选时使用新的输出目录。候选清单和路线重放均输出到本机。正式题目的模型和提示词调整仍只使用开发住宅。[开发验证与批量坐标结果](../logs/2026-11-30-hm3d-start-protocol.md)

首套测试住宅 `HaxA7YrQdEC` 的 8 道首选题已检查，7 道通过、1 道待复核。通过题的首帧哈希与候选位姿已进清单，题目级路线、画面及审核说明留在本机。首批参考路线只需原地转向，后续汇总保留各题的动作数和前进次数，用于解释题集的探索难度。[首套测试住宅验收](../logs/2026-11-30-hm3d-test-hax.md)

第二套测试住宅 `wcojb4TFT35` 的 10 道首选题已检查，9 道通过、1 道待复核。按清单顺序查看同住宅的前两道备用题，登记第 2 道通过题暂补，保留首选和备用的原始分类及相互引用。候选位姿和首帧哈希已入清单，题目级证据留在本机。[第二套测试住宅验收](../logs/2026-11-30-hm3d-test-wcoj.md)

第三套测试住宅 `SUHsP6z2gcJ` 的 10 道首选题已检查，9 道通过、1 道待复核，同住宅第一道备用题通过并暂补。首选和备用的原始分类保留。已登记候选位姿和首帧哈希。[第三套测试住宅验收](../logs/2026-11-30-hm3d-test-suh.md)

第四套测试住宅 `rsggHU7g7dh` 的 11 道首选题全部通过。其中 3 条参考路线有前进动作，最长 10 步。已登记候选位姿和首帧哈希。[第四套测试住宅验收](../logs/2026-11-30-hm3d-test-rsgg.md)

最后两套测试住宅共检查 21 道首选题，20 道通过，另有 1 道同住宅备用暂补。累计 56 道首选通过，含暂补共 59 个可用名额。首套住宅剩 1 个缺额，测试名单尚未冻结。59 条通过路线中 10 条有前进动作，49 条只有转向，结果应按照这种取证难度解读。[最后两套及全量汇总](../logs/2026-11-30-hm3d-test-y9-qp.md)
