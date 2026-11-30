# S1-Easy：可区分物体主表（2026-12-01）

> 目的：把 S1 的主考卷从“12 个同形方块 + 孪生”换成**12 个形状+颜色都不同的物体**，
> 回答“能区分开的物体，PSS 能不能跟住”。S1-Hard/孪生保留为弃权/边界考试。
> 平台：RTX 4070，`device_class=dev`，Isaac 5.1，`frozen_real`。

## 场景

- 12 物体：3 block（0.05 m）+ 3 ball（0.06 m）+ 3 cylinder（0.05×0.07 m）+
  3 cone（0.06×0.07 m），12 种不同颜色；
- 无孪生、无瞬移；保留 4 s 中央遮挡板 + 相机平移（与 S1-Hard 同一运动轨迹）；
- spec：`specs/s1_easy.yaml`，hash `sha256:b1a68355…`；
- 场景构建：`pss/isaac/scene_builder.py` 新增 `builtin://sphere|cylinder|cone`
  （BUILDER_VERSION 1.2）。

## 检测口径

- GroundingDINO Swin-T + DINOv2-small；
- prompt `object.`，`box_threshold=0.2`，`text_threshold=0.2`；
- 不用 spec 类名做 prompt：`ball/block/cylinder/cone` 多标签会返回
  `"block ball cylinder"` 这类复合标签；统一 `object` 让身份只靠位置+外观。
- 检测质量（5 seeds，对 GT 可见实例 0.05 m 贪心匹配）：
  recall 0.877–0.935，precision 0.790–0.898；3D 位置误差 mean 1.7 cm、p90 2.3 cm。

## 结果（5 seeds）

| arm | IDF1 | reappearance | duplicate | retention | slot purity |
|---|---|---|---|---|---|
| **PSS full（pose gate + penalty）** | **0.5758 ±0.0713** | **0.4611 ±0.0891** | 0.7701 | 0.7172 | 0.8802 |
| PSS no_gate | 0.5214 | 0.2984 | 1.2095 | 0.6617 | 0.7076 |
| PSS gate_no_penalty | 0.5324 | 0.3602 | 0.9435 | 0.6644 | 0.8265 |
| PSS shuffle（外观置乱） | 0.5220 | 0.4210 | 0.8889 | 0.6563 | 0.7962 |
| **B2_age150_w0.3（通用长时）** | **0.6196 ±0.0535** | **0.6179 ±0.1347** | 0.5553 | 0.7706 | 0.9042 |
| oracle（上界） | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 |

- oracle = 1.0：评分/匹配管线正常，差距不是指标问题。
- PSS full 仍低于通用长时 SORT-lite（0.576 vs 0.620）；reappearance 0.461 vs 0.618。
- 外观**有贡献但不够**：shuffle 把 IDF1 从 0.576 降到 0.522（−0.054）；
  与 S1-Hard 的“外观零贡献”不同，说明形状/颜色让外观通道开始起作用，但幅度不足以
  撑住重认。
- 放宽 `metric_max_cost` 0.7→0.9→1.1 反而更差（0.551/0.535），说明不是“阈值太严”，
  而是候选本身不够可分；放宽会把 track 拉向错误目标。
- 典型失败：对象重新出现时，正确旧 track 的 appearance 距离 ~0.55–0.73，
  加上 0.2 的 pose penalty 后总分 0.73–0.74 > 0.7 被拒；部分正确 track 仍是
  `active` 状态（只漏 1 帧），不在 `reid_candidates` 里，直接新建 track。

## 判读

**换掉不可分的题目之后，失败没有消失。** 在 12 个可区分物体上，PSS 仍只拿回
46% 的 ID，且低于通用长时跟踪器。瓶颈是**重认规则**（位置门 + 外观阈值 + 只对
dormant 候选做 re-ID），不是“题目不可解”，也不是“检测器漏检”。

这与 S1-Hard 的 dirty 归因一致，但更强：不是“孪生导致”，而是实体层的重认逻辑
在真实检测误差下不够稳。下一步仍是第 2 条（歧义弃权/重认），但验收 bar 必须写成
“在 `B2_age150` 之上显著更好”，否则 claim 不成立。

## 局限

- dev / 5 seeds / 单套件；official 未跑；
- 检测统一 `object` 类，没有类别通道；外观只来自 DINOv2 crop；
- 物体尺寸 5–7 cm，640×480 下约 30–50 px；更大/更高分辨率可能改变结论；
- 遮挡是全域的（整桌被盖 4 s），比“单物体被局部遮挡”更难；这是有意的压力设置，
  但主表应同时报“局部遮挡”子集（待补）。

## 2026-12-01 实体身份表征重做（object-level，opt-in `--identity`）

### 改了什么

把“一张照片的 DINOv2 EMA”换成物体级描述：

- **颜色直方图**：4×4×4 RGB，检测时在 bbox crop 上算，存进 `obs_detections.color_hist`；
- **多视角原型库**：每个 track 存最多 8 个不同视角的 DINOv2 原型，匹配“最像的视角”，
  不再平均成一张模糊脸；
- **形状**：bbox 长宽比；
- **位置**：仍由 tracker 的 pose gate/penalty 提供；
- **歧义跳过**：最佳/次佳差距 < 0.05 时不建新槽（本场景未触发，保留开关）。

代码：`pss/memory/identity.py`、`pss/memory/tracking.py`、`pss/detect/groundingdino.py`、
`pss/detect/replay.py`；`python -m pss replay --identity` 启用。

### 结果（5 seeds，同一批检测）

| arm | IDF1 | reappearance | duplicate | retention | slot purity |
|---|---|---|---|---|---|
| 旧 full（照片 EMA） | 0.5758 | 0.4611 | 0.7701 | 0.7172 | 0.8802 |
| **新 identity** | **0.6229 ±0.0544** | **0.5943 ±0.1018** | **0.6310** | **0.7747** | **0.9088** |
| B2_age150（通用长时） | 0.6196 | 0.6179 | 0.5553 | 0.7706 | 0.9042 |
| oracle | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 |

### 判读

- IDF1 +0.047、reappearance +0.133、duplicate −0.139：物体级描述确实把“照片相似”
  换成了更稳的身份信号，达到预设 bar（IDF1 ≥0.62、reapp ≥0.55、dup ≤0.65）。
- **但仍只是与通用 B2_age150 打平（0.623 vs 0.620），没有显著更好**：
  IDF1 +0.003，reappearance −0.024，duplicate +0.076。不能据此写“架构优势”。
- 颜色是最有效的新信号：同一物体跨遮挡颜色距离 0.315，不同物体 0.681；
  DINOv2 原型只提供小幅增量。
- 仍是“单视角 bbox crop 的颜色直方图”，背景/遮挡板会混进来；没有真正的
  物体级几何/关系上下文；5 seeds 上调权重有过拟合风险。

### 下一步

1. 颜色直方图改为 bbox 中心 60–70% 裁剪，减少背景；
2. 加关系上下文（相对桌边/稳定地标的偏移），不只靠绝对位置；
3. 歧义弃权真正触发（当前 margin 未生效），并把“不确定”传给执行层；
4. official 5 seeds 复测；若仍打平 B2，则 S1 的 claim 只能写“与通用长时跟踪器相当”。
