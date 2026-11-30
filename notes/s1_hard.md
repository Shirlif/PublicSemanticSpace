# S1-Hard 真实场景对比（PSS vs B1/B2）

> 日期：2026-11-25
> 场景：12 物体（8 普通 + 2 组孪生）、真实 GroundingDINO+DINOv2、相机平移、
> 中心遮挡板停留 4 s、两次中途 object_relocate；1 seed。
> 判定：**FAIL**（按预置门槛）。

## 检测器质量（先确认不是检测器拖累）

| 指标 | 值 |
|---|---|
| detections | 556 |
| GT visible | 479 |
| precision | **0.797** |
| recall | **0.925** |

- 修复了“遮挡板 USD 时间采样不推进”的 bug；修复前 precision 0.52、GT 与图像不一致。
- 现在检测器 recall 0.93、precision 0.80，足以作为 PSS 的输入条件。

## 结果

| method | IDF1 | retention | switches | duplicate | reappearance |
|---|---|---|---|---|---|
| **PSS full** | **0.5874** | 0.7088 | 0.92 | 0.7692 | 0.2308 |
| B1 text | 0.5179 | 0.6032 | 1.00 | 0.5000 | 0.0769 |
| B2 SORT | 0.5179 | 0.6032 | 1.00 | 0.5217 | 0.0769 |
| no_entity | 0.0232 | 0.0272 | 35.92 | 0.9729 | 0.0000 |

PSS − 最好基线：

- IDF1：**+0.0696**
- retention：**+0.1056**
- reappearance：**+0.1538**

## 判定：FAIL

预置门槛（见 `eval/prereg_isaac_v1.md` 的同类口径）：

1. PSS IDF1 ≥ 0.70；
2. PSS − 最好基线 ≥ 0.10，且 CI 不跨 0。

实际：

- 绝对 IDF1 **0.587 < 0.70**；
- IDF1 增益 **+0.070 < 0.10**；
- 只有 1 个 episode，CI 退化成一个点，不能声称显著。

**结论：在这套真实硬场景下，PSS 目前不行。** 不能写“PSS 架构有优势”。

## 能看出的方向

- PSS 在 **retention / reappearance** 上领先（+0.11 / +0.15），说明持久槽和外观通道确实在长遮挡后起作用；
- 但 **duplicate 0.77** 很高：PSS 仍然大量分裂/多建 track，吃掉了 IDF1；
- 孪生同色同尺寸 + 相机移动 + 检测器 20% FP，是当前失败的主因；
- B2 在长遮挡下也退化（reappearance 0.077），说明场景确实有区分度，只是 PSS 没拉开足够差距。

## 必须说明的旧数据问题

修复“遮挡板时间采样不推进”之前生成的所有 **带运动遮挡板的 real 图像档** 都不可信：
渲染时板停在起点，而 GT 可见率按板在中间计算，图像与 GT 不一致。
包括：

- `s1_occlusion_real`（旧 0.8942）
- `s1_camera_real`（旧 0.7406）
- `s2_twins` real（旧 0.8267）

这些数必须用修复后的场景重跑；不能引用。`s1_hard` 是修复后生成的，作为当前唯一可信的 real 硬场景结果。

## 下一步（要么过线，要么承认不过）

1. 先跑 **5 seeds** 的 `s1_hard`，确认 0.587 不是单 episode 波动；
2. 修 duplicate：3D 去重/更好的 ReID 阈值/孪生弃权；
3. 如果 5 seeds 后仍 <0.70 或增益 <0.10：**承认 PSS 在这个基准上不优于通用跟踪器**，不要包装；
4. 把结论写进正式报告，标 dev，不冒充 official。

## 视觉混淆控制（2026-11-25）

把每帧检测的 appearance embedding 随机打乱后：

| 条件 | IDF1 | retention | duplicate | reappearance |
|---|---|---|---|---|
| PSS full | 0.5874 | 0.7088 | 0.7692 | 0.2308 |
| PSS full + 打乱 embedding | 0.5159 | 0.6317 | 0.9231 | 0.1538 |
| B2 SORT | 0.5179 | 0.6032 | 0.5217 | 0.0769 |

打乱后 PSS 正好落到 B1/B2 水平。说明 **+0.07 IDF1 主要来自 DINOv2 外观通道，
不是 PSS 结构**。详细控制与待补项见 `notes/visual_confound.md`。


## 2026-11-30 5-seed 复跑（§11.1 第 2/3 条）

> 平台：RTX 4070 Laptop 8GB，Isaac 5.1，`device_class=dev`；检测档 `frozen_real`；
> spec hash `sha256:37f0c8b8b823b56aaaa8a4dc1a0c1873934f925c4e56e2158c7ed5f6e7ca286f`；
> bundle `bundles/dev/s1_hard/37f0c8b8/seed0..4`。

| seed | IDF1 | retention | duplicate | reappearance |
|---|---|---|---|---|
| 0 | 0.5484 | 0.6614 | 0.9231 | 0.2308 |
| 1 | 0.5183 | 0.6474 | 1.0833 | 0.2667 |
| 2 | 0.5586 | 0.6760 | 1.1538 | 0.3125 |
| 3 | 0.5957 | 0.7154 | 0.9167 | 0.3077 |
| 4 | 0.6049 | 0.7289 | 1.0833 | 0.1538 |
| **mean ± 95% CI** | **0.5652 ± 0.0311** | **0.6858 ± 0.0307** | **1.0321 ± 0.0933** | **0.2543 ± 0.0572** |

Baselines（同样 5 seeds）：

| method | IDF1 | retention | duplicate | reappearance |
|---|---|---|---|---|
| full | 0.5652 | 0.6858 | 1.0321 | 0.2543 |
| no_entity | 0.0236 | 0.0288 | 0.9717 | 0.0000 |
| B1_text | 0.4941 | 0.5901 | 0.5408 | 0.0529 |
| B2_sort | 0.4920 | 0.5879 | 0.6129 | 0.0949 |

Deltas（按 episode 配对 bootstrap，95% CI）：

- full − B1：IDF1 **+0.0711 [+0.0418, +0.1003]**；retention +0.0958 [+0.0657, +0.1259]；
  reappearance +0.2014 [+0.1423, +0.2629]。
- full − B2：IDF1 **+0.0732 [+0.0385, +0.1079]**；retention +0.0979 [+0.0617, +0.1341]；
  reappearance +0.1594 [+0.1019, +0.2363]。

判定（预注册 bar：IDF1 ≥ 0.70；增益 ≥ 0.10 且 CI 不跨 0）：

- 绝对 IDF1 **0.5652 < 0.70** → FAIL；
- 相对最好基线增益 **+0.073 < 0.10**（CI 不跨 0，但幅度不够）→ FAIL。

**结论：5 seeds 下 PSS 仍不优于通用跟踪器，负结果确认。** 不能写“PSS 架构有优势”。

## 根因与修复（相机）

- 5-seed 复跑一开始被 `Camera.initialize(attach_rgb_annotator=True)` 的
  `TypeError: Unable to write from unknown dtype, kind=f, size=0` 阻断；
  根因是 Isaac env 的 `numpy 2.4.6` / `pandas 3.1.1` 与 Isaac Sim 5.1 要求的
  `numpy==1.26.0` 不兼容（`omni.graph`/`omni.syntheticdata` 按 numpy 1.x 编译）。
- 修复：`pip install "numpy==1.26.0" "pandas==2.2.3" --no-deps`；之后 5 seeds 正常。
- 1-seed 旧结果（0.5874）与新 5-seed 的 seed0（0.5484）略有差异，来自场景重建与
  seed 抖动；**以 5-seed 表为准**，1-seed 只作历史对照（`scorecards/s1_hard_1seed.*`）。

## 2026-12-01 修复：pose-gated re-ID（IDF1 0.565 → 0.632）

> 平台：RTX 4070，`device_class=dev`；同一批 bundle 的副本
> `bundles/dev/s1_hard_reid_gate/37f0c8b8/seed0..4`；检测档 `frozen_real`。
> 结果：`scorecards/s1_hard_reid_gate.{json,md}`。

### 根因

`AppearanceMetric` 的 re-ID 分支完全忽略位置，只按 DINOv2 余弦距离配对。
seed0 的轨迹可以直接看到后果：`obj_0005` 从 cube_00 的 `(0.258, -0.224)` 一路漂到
cube_01 的 `(-0.187, 0.109)`，跨了 0.55 m；随后评估把 cube_00 改配给 `obj_0001`，
两条同色 track 完成了一次 ID 互换。occlusion + 同色 cube + 检测器 20% FP 是触发条件。

### 修复

`TrackerConfig.reid_pose_gate_enabled`：re-ID 先按 **last-known position** 做 0.25 m 硬门，
再加 0.2 的 pose 惩罚；oracle 档保持 `False`，行为不变。代码见
`pss/memory/tracking.py`、`pss/runtime/variants.py`。

### 结果（5 seeds，同 bundle）

| metric | before | after | delta |
|---|---|---|---|
| IDF1 | 0.5652 | **0.6324** | +0.0672 |
| id_retention | 0.6858 | 0.7529 | +0.0671 |
| id_switches | 1.1667 | 0.8833 | −0.2834 |
| duplicate_rate | 1.0321 | **0.6465** | −0.3856 |
| reappearance_rate | 0.2543 | 0.4215 | +0.1672 |
| slot_purity | 0.7033 | 0.8696 | +0.1663 |

逐 seed IDF1：0.7694 / 0.5638 / 0.5405 / 0.6777 / 0.6107。

### 判定与剩余缺口

- 绝对 IDF1 **0.6324 < 0.70**，仍 FAIL；重复建槽从 1.03 降到 0.65，方向正确。
- 按均值对比 B1/B2（0.4941 / 0.4920），IDF1 增益约 +0.14，已超过 0.10 门槛；
  **但未重跑 paired baseline，不能据此改判**。
- 剩余分裂按类型：每个 seed 有 2 次 `object_relocate` 瞬移（0.37–0.59 m，pose 门必然
  拒绝）+ 10–15 次遮挡结束时的同时重认。后者是同一帧多目标重现 + 检测器位姿噪声，
  正确 track 可能被判给相邻目标；不是继续调 pose 门能解决的。
- 下一步：item 2 孪生弃权；或在 re-ID 前做帧内 3D 去重 / active+dormant 联合分配。

## 2026-12-01 归因消融：通用长时跟踪器复现并略超 full（**dirty**）

> 运行目录：`research/s1_hard_ablation/`；产物：
> `05_ablation/ablation_table.md`、`results.md`、`results.json`、`attribution.md`。
> 同一批 5 seeds、`frozen_real`、dev；评分口径冻结。

### 结果

| arm | IDF1 | Δ vs full | reappearance | duplicate |
|---|---|---|---|---|
| full（pose gate + penalty） | 0.6324 | — | 0.4215 | 0.6465 |
| no_gate（pre-fix） | 0.5652 | −0.067 | 0.2543 | 1.0321 |
| gate_no_penalty | 0.5686 | −0.064 | 0.2363 | 0.8620 |
| no_memory | 0.4917 | −0.141 | 0.0404 | 0.5724 |
| B1_text | 0.4941 | −0.138 | 0.0529 | 0.5408 |
| B2_sort（max_age=10，最佳 w=0） | 0.4978 | −0.135 | 0.1103 | 0.6263 |
| **B2_age150_w0.0** | **0.6522** | **+0.020** | **0.5338** | 0.6454 |
| **B2_age150_w0.3** | **0.6537** | **+0.021** | **0.5800** | 0.5476 |
| shuffle / a2_const | 0.6326 / 0.6318 | ~0 | ~0.45 | ~0.64 |

### 关键判读

1. **通用长窗口复现并略超**：把 B2 的 `max_age` 从 10 调到 150（不新增 PSS 组件），
   IDF1 0.492 → **0.6522/0.6537**，高于 full 0.6324；paired Δ +0.020/+0.021，
   CI 跨 0，属“可比增益”。按 A4，判 **dirty**。
2. **记忆组件单独 ≈ 无记忆基线**：`no_memory` 0.4917 vs `B1_text` 0.4941，
   逐 seed 差 0/0/−0.010/−0.002/0，CI [−0.006, 0]。
3. **外观通道零贡献**：`shuffle` +0.0001、`a2_const` −0.0006，CI 均跨 0。
4. **硬门近乎惰性**：`no_gate` 0.5652 ≈ `gate_no_penalty` 0.5686；有效的是 0.2 的
   pose soft penalty，且逐 seed 效应由 seed0 主导
   （+0.221/+0.046/−0.018/+0.082/+0.006）。
5. **孪生不是主因**：twin 组 distinct pred/GT 1.55、主导 ID 0.783；
   non-twin 1.95 / 0.738。
6. **合成噪声不可区分**：noisy reappearance=1.0、duplicate=0；真实失败来自
   frozen_real 的定性检测误差。

### 结论

在 S1-Hard 上，PSS 实体层相对默认 B1/B2 的 +0.14 主要由 **track 保留窗口**
解释；通用 SORT-lite 只要把 `max_age` 调到与 PSS 相同（150），就达到并略超 full。
当前 PSS 的 pose penalty 与外观度量没有超过这个通用对照，**不能写成架构优势**。

refine（一条）：需要一个 PSS-specific 机制（孪生/歧义弃权，或 appearance-confident
re-ID）在 `max_age=150` 的通用对照上仍显著胜出；否则把该 claim 降级为
“通用长时关联”。这正是解决队列第 2 条（孪生弃权）的入口。
