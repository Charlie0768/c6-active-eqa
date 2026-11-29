# C6 · HM3D 住宅、题目与起点清单

完整清单在 [hm3d_episode_plan.json](../data/hm3d_episode_plan.json)。每道题有 OpenEQA ID、题干、题型、住宅、划分、首选或备用状态和起点引用。坐标、朝向、校验哈希和场景文件路径也在同一文件内。

## 划分

| 划分 | 住宅 ID | 场景包状态 | 匹配题数 | 首选 | 备用 |
| --- | --- | --- | ---: | ---: | ---: |
| 开发 | `GLAQ4DNUx5U` | 本机已验证 | 11 | 8 | 3 |
| 开发 | `tQ5s4ShP627` | 待取 minival | 6 | 4 | 2 |
| 测试 | `HaxA7YrQdEC` | 待取 minival | 8 | 8 | 0 |
| 测试 | `wcojb4TFT35` | 待取 minival | 13 | 10 | 3 |
| 测试 | `SUHsP6z2gcJ` | 待取 minival | 13 | 10 | 3 |
| 测试 | `rsggHU7g7dh` | 待取 minival | 14 | 11 | 3 |
| 测试 | `y9hTuugGdiq` | 待取 minival | 14 | 11 | 3 |
| 测试 | `Qpor2mEya8F` | 待取 minival | 12 | 10 | 2 |
| 总计 | 8 套 | 1 套本机、7 套待取 | 91 | 72 | 19 |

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
| `tQ5s4ShP627` | 用什么擦洗手台上的洒漏物 | 待场景 |
| `tQ5s4ShP627` | 毛巾挂在哪，洗完不用走出淋浴间就能拿到 | 待场景 |
| `tQ5s4ShP627` | 狗晚上睡在哪里 | 待场景 |
| `tQ5s4ShP627` | 第一间卧室电视旁画中的卡通角色 | 待场景 |

本机共有 4 个已登记的坐标和四元数，导航网格均确认可走。三个新起点已经用 Habitat-Sim 0.3.3 和当前 960×540 配置重放实际转向，四道对应的开发题都有可核对的转向后证据帧。`seed17_smoke` 用于复现既有工程轨迹，这个起点对其他四道首选题的取证距离仍待核。检查图片位于 `runs/2026-11-29-hm3d-episode-plan/`。

## 资产和起点验收

取 Habitat 版 minival 场景包约 390 MB。解包后以 `data/raw/route-a/minival/008xx-住宅ID/` 为场景目录，逐套核对 `.basis.glb` 和 `.basis.navmesh`，再记录文件哈希。无凭据的限量 HTTP 请求最终返回 HTML，尚未取得场景包。Matterport 的学术权限由有权限的账号申请。 [包清单](https://github.com/matterport/habitat-matterport-3dresearch#-downloading-hm3d-v02) · [访问入口](https://matterport.com/partners/meta)

OpenEQA 公布的历史位姿链接显示过期，本地 `states.tgz` 是 HTML。若能恢复官方位姿，按场景和题目登记来源与首帧。若采用课程允许的自定义起点，清单已为待取场景的每道题记录由 question ID 导出的固定候选种子。用登记的 navmesh 产生候选点，离线核查能否在 20 步内拍到足以判题的证据，然后为每题冻结位置、朝向、首帧和所用场景版本。B0–B3 共用当题起点。开发调试放在开发住宅，正式测试在冻结后开始。起点和人工证据记录用于环境初始化及离线验收，模型输入沿用 RGB、题干和各策略定义的观察。 [OpenEQA 历史位姿说明](https://github.com/facebookresearch/open-eqa/blob/main/data/README.md#hm3d)
