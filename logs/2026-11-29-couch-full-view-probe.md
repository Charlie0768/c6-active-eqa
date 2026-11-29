# 2026-11-29 · 沙发题全貌对照

## 本轮目标

用户要求继续上一工作单。为同一套住宅的沙发形状题取得一张可看到沙发两端的画面，用 B2 原模型和原四图提示词对照旧的局部视角。单独检查答案是否与 OpenEQA 参考一致，以及引用的图片能否支持回答。

## 参考画面

先从导航网格上目检候选视角，再用 `scripts/couch_evidence_probe.py render` 从原 seed 17 起点逐步执行人工指定动作。起点位姿和首帧 SHA-256 与原 B2 一致。向后转两次后直走 12 步，再转回、微调水平角度并低头。第 18 步同时拍到沙发两端和弯曲的坐面。桌子仍遮住一小段前缘。参考路线共 20 步、0 次碰撞，累计移动 3.049 米。微调和低头是此路线专用的相机动作，超出了当前 B2 的三动作集合。记录保存在 `runs/2026-11-29-couch-evidence/manual/`。

## 四图结果

原题为 “What shape is the couch in the living room?”。OpenEQA 参考为 C 形。固定 Qwen3-VL-2B-Instruct MLX 4-bit 权重、MLX-VLM 0.7.6、960×540、四张图、B2 原提示词和生成参数。第一次补证只替换原第 3 张。第二次把补证组的第 2、3 张互换，四张图的内容相同。模型输入仅含原题、提示词和 RGB 图。

| 输入 | 模型回答 | 引用 | 核对 |
| --- | --- | --- | --- |
| 原 B2 四图，位次 3 是原轨迹第 13 步 | `rectangular` | 第 3 张 | 复现旧输出，局部画面不足以判断整体 |
| 全貌放在位次 3 | `L-shaped` | 第 3 张 | 找对图片，形状与参考不符 |
| 同一全貌移到位次 2 | `L-shaped` | 第 1 张 | 形状与参考不符，引用的是起点墙面 |

三次回答均可按现有 JSON 规则解析。输出、图号和逐图哈希见 `runs/2026-11-29-couch-evidence/comparison.json`。对照图为同目录的 `couch-view-comparison.png`。人工参考视角能在相同起点上实际走到，但这次试验只覆盖一道题、一个全貌视角和两种排列。

## 验证与复现

18 项项目测试通过。人工轨迹共 21 张 RGB，每张哈希与记录一致。比较时复核了权重、原清单、三组图像哈希、只换第 3 张的主对照、只对调第 2、3 张的图序对照。基于父提交 `748869a`，本次 Mac 离线推理费用为 ¥0。

```bash
runs/habitat-env/bin/python scripts/couch_evidence_probe.py render \
  --scene data/raw/route-a/example/GLAQ4DNUx5U.basis.glb \
  --run runs/couch-reference-reproduction
HF_HUB_OFFLINE=1 .venv-vl/bin/python scripts/couch_evidence_probe.py answer \
  --baseline runs/habitat-couch-b2-strategy-v2-20 \
  --manual runs/couch-reference-reproduction --full-step 18 \
  --output runs/couch-reference-reproduction/comparison.json
```

## 下一步

固定本轮三组图，离线对照原提示词与明确要求先定位支持图、再描述可见轮廓的提示词。分别检查形状和引图，尤其是全貌移到第 2 张后能否正确引用。再决定是否需要更换 VLM 或改变相机控制。
