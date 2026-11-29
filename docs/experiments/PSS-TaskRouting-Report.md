# PSS 任务条件化路由实验报告（R0–R6）

> 日期：2026-11-29
> 计划：`docs/plans/PSS-任务条件化路由实验计划.md`
> 结果：`eval/results/task_routing/`（`rows.json`、`r0.json`–`r6.json`、`r4b.json`、`summary.json`、`TASK_ROUTING_REPORT.md`）
> 状态：R0–R4b 已执行。R3 预注册全部通过、`H_GO`；R4b 投票对照显示声明的 uniform vote 在 LOTO 上不输 gate（contact +0.045、distance −0.014、material 打平），**默认路径切到 calibrated uniform vote**；authority gate 保留 opt-in。R4/R4b 的 material LOTO 仍失败 → 剩余瓶颈是跨任务校准迁移。

---

## 0. 一句话

**在 4 任务 × 6 seeds 的 MuJoCo proxy 套件上，`task_gate` 在每个任务上都不低于 cal 选出的最佳单通道（R3 预注册全过、`H_GO`），但没有复现计划的前提“固定 fusion 在接触任务上被 force 支配”：contact 上 fixed uniform 0.763、fixed logistic 0.781，均不低于 gate 0.770。声明权威表在 contact/distance/occlusion 与单通道一致，在 material 不一致（audio 0.250 vs tactile 1.000）。R4b 补跑的投票对照显示：声明的 calibrated uniform vote 在 leave-one-task-out 上不输 gate（contact 0.647 vs 0.602；distance 0.986 vs 1.000；material 0.250 打平），任务内 contact 只低 0.007；test 上 oracle 选臂最高到 0.745（contact raw_median）和 0.324（material raw_uniform），但这是 test 选择，只作诊断。因此默认路径切到 calibrated uniform vote，authority gate 保留 opt-in。但投票也没有通过 LOTO bar（contact 0.647 vs 0.760；material 0.250 vs 1.000），说明剩余瓶颈是跨任务校准迁移，不是投票规则。**

---

## 1. 设计与口径

### 1.1 四个任务（二值化）

| task | 正类 | GT 来源 | 可用通道 |
|---|---|---|---|
| `contact` | 物体-物体接触 ≥1 N | MuJoCo 接触力 | force, tactile, geometry, audio |
| `distance` | 表面间隙 ≤0.06 m（near） | 干净位姿 + 半径 | geometry, vision |
| `material` | hard（hardness ≥0.65） | 声明的 hardness | audio, tactile, force |
| `occlusion` | 两物体均可见 | 相机→物体射线与遮挡板求交 | vision, force |

- 这是**第一版二值化**。distance 额外记录 near 帧的 left/right/above/below 关系，并报告 exact-4（near 帧、routed 关系通道）。
- material 的 hardness 通过 MuJoCo `geom_solref` 的 contact time constant 进入物理（hard 0.005 s、soft 0.030 s），因此 duration/penetration 有真实物理差异；但 audio/tactile 仍是**从接触力学合成的 proxy**，不是真实传感器。
- occlusion 的 GT 是几何射线/盒求交，独立于 vision 通道看的渲染 mask。

### 1.2 数据划分与规模

- seeds：`0,1 = train`，`2 = cal`，`3,4,5 = test`；test 只在最终评估一次。
- 每 seed：contact 6（3 kind × 2 mismatch）、distance 8（8 方位）、material 6（3 hardness × 2 drop height）、occlusion 3（sweep/partial/clear）。
- 缓存：**138 个 pair-series**；contact/distance/occlusion 有 render 或 contact frames，material 只评估接触帧。
- 校准协议：每通道 1D logistic 在 train 上拟合；`T`/`gamma`/事件阈值在 cal 上选；最后在 cal 上对融合概率做一次 Platt scaling（阈值同步变换，决策不变）；test 不参与拟合/选择。

### 1.3 指标

- 主指标：**frame-level F1**（预注册 bar 使用它）。
- contact 额外报告 **event-level F1**（原始 ContactEvent 口径：同 pair + IoU≥0.3 或 onset≤50 ms）。
- distance 报告 near 帧 exact-4。
- 诊断：权威通道权重、ECE、abstention precision/coverage、路由延迟。

---

## 2. R0：单通道 baseline 与权威表

### 2.1 结果

| task | cal 选出的最佳单通道 | test F1 | test-best 通道 | test F1 | 声明权威 | 权威 F1 | 一致? |
|---|---|---:|---|---:|---|---:|---|
| contact | audio | 0.760 | force | 0.770 | force | 0.770 | 是（−0.010） |
| distance | geometry | 1.000 | geometry | 1.000 | geometry | 1.000 | 是 |
| material | tactile | 1.000 | tactile | 1.000 | audio | 0.250 | **否（+0.750）** |
| occlusion | vision | 1.000 | vision | 1.000 | vision | 1.000 | 是 |

contact 的分通道 frame/event F1：

| channel | frame F1 | event F1 | event tp/fp/fn |
|---|---:|---:|---|
| force | 0.770 | 0.923 | 12/2/0 |
| tactile | 0.605 | 1.000 | 12/0/0 |
| geometry | 0.100 | 0.667 | 9/6/3 |
| audio | 0.760 | 1.000 | 12/0/0 |

material 的分通道 frame F1：`force 1.000`、`tactile 1.000`、`audio 0.250`。

### 2.2 判定

- **R0_pass = False**，唯一原因是 material：声明的 audio 权威（0.40）在本 proxy 上只有 0.250 F1；tactile 与 force 都是 1.000。audio proxy 是“接触时长 + 冲量”，medium（hardness 0.55）的 duration 落在 soft 与 hard 之间，被 audio 判成 hard；这是 proxy 的设计结果，不是路由 bug。
- contact 的“一致”是**宽松一致**：cal 选出的最佳是 audio，force 与它相差 0.010；test-best 才是 force。更关键的是，tactile/audio 在 event 口径上都是 1.000，force 反而有 2 个 FP。**本套件的 tactile/audio 是从同一接触信号合成的 near-oracle 通道，无法用来验证“真实传感器下 force 权威”的表。**
- distance/occlusion 的权威表与单通道一致；geometry/vision 在各自 proxy 上是 oracle-like。

---

## 3. R1：声明先验（无 R）vs 固定 fusion

| task | best single | fixed uniform | fixed logistic | task_oracle | oracle − uniform |
|---|---:|---:|---:|---:|---:|
| contact | 0.760 | 0.763 | 0.781 | 0.770 | **+0.008** |
| distance | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| material | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| occlusion | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |

- **R1_pass = True**：`task_oracle` 在 contact 上略高于 fixed uniform（+0.008），其余打平。
- 但 **fixed logistic 在 contact 上 0.781，高于 task_oracle 0.770**。也就是说，固定权重的 per-task logistic 并不比声明 A 差；计划前提中的“固定 fusion 被 force 支配”在本套件**没有复现**。
- 原因：本 contact 任务是 frame-level，tactile/audio/geometry 都能提供互补的帧级证据；uniform/logistic fusion 可以利用它们。原始 ContactEvent 的负结果是在 event-level、且 geometry 被负系数惩罚的 C2 模型上得到的，不能直接搬到本套件。

**因此，§6.1 的 “fixed fusion 明显差时 gate 要 +0.05” 在本套件没有可检验的 cell：没有任何 task 满足 `fixed_fusion < best_single − 0.02`。** 这是一个**未检验**的 bar，不是通过。

---

## 4. R2：可靠性估计

| task | channel | mean err | corr online（帧） | corr online（场景） | corr known（场景） | 单调? |
|---|---|---:|---:|---:|---:|---|
| contact | force | 0.030 | 0.22 | **0.83** | 0.37 | 是 |
| contact | tactile | 0.077 | 0.75 | **0.91** | — | 是 |
| contact | geometry | 0.761 | −0.07 | **−0.32** | 0.06 | **否** |
| contact | audio | 0.038 | 0.30 | **0.82** | 0.39 | 是 |
| distance | geometry | 0.000 | 0.39 | —（perfect） | — | 是 |
| distance | vision | 0.077 | 0.34 | 0.09 | — | 是 |
| material | audio | 0.857 | 0.46 | 0.58 | — | 是 |
| material | tactile | 0.007 | **−0.62** | **−0.55** | — | **否** |
| material | force | 0.000 | 0.60 | 0.46 | — | 是 |
| occlusion | vision | 0.000 | —（perfect） | — | — | 是 |
| occlusion | force | 0.490 | —（constant） | — | — | 是 |

- **R2_pass = True**（≥一半 task/channel 有正相关或单调），但失败项是实质性的：
  - contact **geometry** 的 online R 与误差反相关（−0.32）：geometry mismatch 越高，R 反而越高，因为 online 估计只用“与 force/tactile 的分歧”，而 mismatch 方向会让 geometry 在 near-miss/静置段给出高证据。
  - material **tactile** 的 R 与误差反相关（−0.55）：tactile 的 confidence-like R 把 medium 判得和 hard 一样高，而 medium 的 label 是 0。
  - occlusion vision **perfect**（误差 0），corr 无定义；force 恒定 0.5，R 无方差。不能把“无定义”读成“校准好”。
- known R 只在 contact force 上有跨场景方差（sigma/dropout/delay 随 seed/kind 变化），所以多数 known 相关为 `—`；这符合预期，也说明 known R 不足以区分同配置内的观测质量。

---

## 5. R3：路由 gate

### 5.1 主表（test，covered frames）

| task | best single | fixed uniform | fixed logistic | task_oracle | task_gate | gate−best | gate−fixed | coverage | 权威权重 | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| contact | 0.760 | 0.763 | 0.781 | 0.770 | **0.770** | +0.010 | +0.008 | 1.000 | 0.893 | 0.023 |
| distance | 1.000 | 1.000 | 1.000 | 1.000 | **1.000** | 0.000 | 0.000 | 1.000 | 0.985 | 0.000 |
| material | 1.000 | 1.000 | 1.000 | 1.000 | **1.000** | 0.000 | 0.000 | 1.000 | 0.984* | 0.000 |
| occlusion | 1.000 | 1.000 | 1.000 | 1.000 | **1.000** | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 |

\* material 的权威权重是 **audio+tactile 之和**；单通道最大权重约 0.49，计划里“权威通道 ≥0.50”的 bar 对双权威任务按“权威集合之和”解释（否则按单通道永远不可能 ≥0.50）。

- `task_gate` / `task_gate_known` / `task_gate_learned` / `task_gate_no_abstain` 在四个任务上 F1 相同（本套件里 R 和 learned gamma 没有改变决策）。
- distance exact-4：**1.000（n=72）**。
- 路由延迟：contact 0.054 ms、distance 0.037 ms、material 0.728 ms、occlusion 0.036 ms / 帧，均 ≤5 ms。
- 权威权重与非权威最大权重：contact 0.893 vs 0.055；distance 0.985 vs 0.015；material 0.984 vs 0.016；occlusion 1.000 vs 0.000；差距均 ≥0.20。
- ECE：contact 0.023、其余 ≤0.001，均 ≤0.05。
- abstention：`tau_w=0`（cal 上选不到 precision≥0.90 且 coverage≥0.90 的阈值），test 上 n_abstain=0；因此 **abstention 未被执行**，不宣称。

### 5.2 预注册与 H

- `preregistration.ok = True`；mismatches 为空；`not_exercised` 为四个任务的 abstention（n_abstain=0）。
- **H = H_GO**：每个任务 gate ≥ cal-selected best single −0.02。contact 的 +0.010 是唯一非零增量。
- **但这个 H_GO 的强度有限**：fixed-fusion recovery bar 未检验；gate 也没有超过 fixed logistic（contact 0.770 vs 0.781，−0.011）。正确写法是“gate 不劣于最佳单通道”，不是“gate 优于固定融合”。

### 5.3 contact event-level（诊断）

| arm | event F1 | P | R | tp/fp/fn |
|---|---:|---:|---:|---|
| `single_force` | 0.923 | 0.857 | 1.000 | 12/2/0 |
| `single_tactile` | 1.000 | 1.000 | 1.000 | 12/0/0 |
| `single_audio` | 1.000 | 1.000 | 1.000 | 12/0/0 |
| `fixed_fusion` | 1.000 | 1.000 | 1.000 | 12/0/0 |
| `task_gate` | 0.923 | 0.857 | 1.000 | 12/2/0 |

- event 口径上 fixed fusion 1.000，gate 0.923；gate 的 force 权重 0.89 把 tactile/audio 压到 0.02–0.06，反而保留了 force 的 2 个 FP。**这是声明先验在本 proxy 上的真实代价**，也是 R0 不一致的后果。
- event test 只有 12 个 GT 事件（3 个 test seed × 4 事件），event F1 已饱和；不能据此做显著性结论。

---

## 6. R4：跨任务 / 跨条件

| task | LOTO gate | LOTO best single | Δ | pass | LOCO 条件 | LOCO gate | LOCO best |
|---|---:|---:|---:|---|---|---:|---:|
| contact | 0.602 | 0.760 | **−0.158** | **False** | high_delay | 0.440 | 0.554 |
| distance | 1.000 | 1.000 | 0.000 | True | far_angles | 1.000 | 1.000 |
| material | 0.250 | 1.000 | **−0.750** | **False** | hard | 1.000 | 1.000 |
| occlusion | 1.000 | 1.000 | 0.000 | True | clear | 1.000 | 1.000 |

- LOTO 用**uniform prior**（不把 held-out task 的声明 A 给它），在其余 3 个任务的 train/cal 上拟合每通道校准和 T/阈值，再在 held-out task 的 test 上评估。
- contact LOTO 0.602：audio 在其余任务中没有训练样本，校准退化为 identity；geometry/force 的分布也不同。material LOTO 0.250：audio/tactile/force 的 pooled 校准来自 contact，无法迁移到 material 的 event-level 常量分数。
- **R4_pass_loto = False；R4_pass_loco = False**（contact high_delay 0.440 < 0.554−0.03）。
- 结论与计划停止规则一致：**路由依赖任务先验，不能自动迁移；必须用 declared task 或任务分类器，不能宣称跨任务泛化。**

---

## 7. R5：缺失 / 不可信 / 冲突权威

主 gate 关闭了 conflict abstention（`tau_d=1.01`）。原因：在 R3 的 `tau_w` + `tau_d=0.8` 组合下，contact 的 coverage 掉到 0.244；即使只用 `tau_d=0.8`、`tau_w=0`，coverage 也只有 0.72——force 与 geometry 的正常分歧会被当成冲突。R5 改成**显式扫描 `tau_d`**，报告 trade-off。

| task | mode | F1 | coverage | abstain precision | 权威权重 |
|---|---|---:|---:|---:|---:|
| contact | control | 0.770 | 1.000 | — | 0.893 |
| contact | missing_authority | 0.132 | 0.810 | 0.014 | 0.000 |
| contact | untrusted_authority | 0.024 | 1.000 | — | 0.726 |
| contact | conflict | 0.024 | 1.000 | — | 0.893 |
| contact | missing_non_authority | 0.770 | 1.000 | — | 0.974 |
| distance | control | 1.000 | 1.000 | — | 0.985 |
| distance | missing_authority | 0.971 | 0.429 | 0.177 | 0.000 |
| distance | untrusted_authority | 0.576 | 1.000 | — | 0.950 |
| distance | conflict | 0.444 | 1.000 | — | 0.985 |
| material | control | 1.000 | 1.000 | — | 0.984 |
| material | untrusted_authority | 1.000 | 1.000 | — | 0.976 |
| material | conflict | **0.000** | 1.000 | — | 0.984 |
| material | missing_non_authority | **0.250** | 1.000 | — | 0.998 |
| occlusion | control | 1.000 | 1.000 | — | 1.000 |
| occlusion | missing_authority | — | 0.000 | 0.571 | 0.000 |
| occlusion | untrusted_authority | 0.000 | 1.000 | — | 1.000 |
| occlusion | conflict | 0.000 | 1.000 | — | 1.000 |

`tau_d` 扫描（`r5.json` → `tau_d_sweep`）的关键点：

- contact conflict/untrusted：`tau_d=0.70` 时 coverage 0.720、abstention precision 0.871、F1 0.032；不陷时 F1 0.024、coverage 1.0。
- distance conflict：`tau_d=0.90` 时 coverage 0.298、precision 0.864、F1 0.780；不陷时 F1 0.444、coverage 1.0。冲突弃权能把 covered F1 从 0.444 提到 0.780，但只覆盖 30%。
- occlusion conflict：`tau_d=0.50` 时 coverage 0.429、precision 1.000、F1 0；视觉得分被翻转时，force 0.5 与 vision 的冲突能触发弃权。

判定：

- **R=0.2 的 untrusted 标记不足以压过尖锐的 prior**：contact/distance/occlusion 的 untrusted/conflict 仍然主要跟随被翻转的权威通道（权重 0.73–1.00），F1 掉到 0–0.58。计划里“权威不可信时降级/弃权”在本 gate 上**没有兑现**；需要更明确的 trust floor 或冲突规则。
- missing_authority 时 contact/distance 会降级到辅助通道（coverage 0.81/0.43），但 F1 和 abstention precision 都不达标；occlusion 在 vision 缺失时全部弃权（正确，因为 force 无信息）。
- **abstention 不能宣称**：主 gate 的 `tau_w` 选择器在 cal 上找不到 precision≥0.90 且 coverage≥0.90 的阈值，最终关闭；R5 的冲突弃权是覆盖率换精度。

---

## 8. R6：PSS 集成与默认化

- `TaskRoutingLayer` 已能对 `FrameRow` 输出 `RouteDecision`，并把 `route`/`weights`/`reliability`/`abstain` 写入 `ContactEvent.provenance` 与 `ContactEvidence.metadata`，同时输出 audit record。
- 示例（`r6.json`）：contact 测试事件 `grid_collide_2obj_clear_m0_s3`，GT=1，gate probability 0.964，decision 1；route weights `force 0.834, tactile 0.076, geometry 0.082, audio 0.008`；online reliability `force 0.30, tactile 0.64, geometry 0.69, audio 0.34`。这个例子说明**prior 可以在 R 很低时仍主导**（force 权重 0.83 vs R 0.30），这是 R5 untrusted 失败的机制。
- 最终决策：**authority gate `keep_experimental`（opt-in）**。理由：
  1. R3 预注册通过，但 fixed-fusion recovery bar 未检验，gate 没有超过 fixed logistic；
  2. LOTO 在 contact/material 失败，LOCO 在 contact high_delay 失败；
  3. R5 的 untrusted/conflict 弃权不可靠，abstention 未被执行。
- **R4b 之后，默认路径改为 `VotingLayer`（calibrated uniform vote）**：投票在 LOTO 上优于 gate，任务内只低 0.007；gate 不删除，保留为 opt-in 诊断。`VotingLayer` 的 `RouteDecision` 里没有权威先验，`authority={}`，权重是均匀/可靠性权重，audit 记录 `kind=vote_decision`。
- 建议：contact 用 vote 或 force 单通道；distance/material/occlusion 用 vote；gate 只在“只有一个通道有信息且任务已知”时作为 opt-in 对照。material LOTO 的 0.324 需要先修跨任务校准，不能靠换投票规则解决。

---

## 9. 停止规则对照

| 观测 | 计划规则 | 本实验结果 | 动作 |
|---|---|---|---|
| `task_gate` < `best_single` −0.02 | 路由有代价 | 否；四个任务都 ≥ best −0.02 | 继续，但不默认化 |
| fixed fusion 差的 task 上 gate < +0.05 | 路由没兑现 | **未检验**：没有 task 的 fixed fusion 明显差 | 不宣称 “修复固定融合” |
| 权威通道权重 <0.50 | 路由没听先验 | 否；0.893/0.985/0.984/1.000 | 通过（material 按权威集合和） |
| leave-one-task-out 失败 | 路由记任务，不泛化 | **是**：contact −0.158、material −0.750 | 用 declared task；不宣称自动迁移 |
| abstention precision <0.90 | 弃权不可靠 | **是/未执行**：主 gate 关闭；R5 冲突弃权 coverage 低 | 不宣称 abstention |
| 某任务 fixed fusion 已最好 | 该任务不需要 gate | **contact**：fixed logistic 0.781 > gate 0.770 | contact 保留 fixed/single，不强行路由 |

---

## 10. 边界与未测

1. **MuJoCo 图元是 proxy**；force/tactile 近 oracle，audio 是从 force/接触时长合成的 proxy，vision 是渲染 RGB-D/segmentation；没有真实传感器，不声称 sim2real。
2. **material 的 hardness 通过 `geom_solref` 进入物理**，但 audio/tactile 仍是接触力学的合成通道；force 的 raw peak 在 test 上 1.000，说明本 proxy 里 force 是最强 material 通道，与声明的 audio/tactile 权威相反。这是 proxy 结论，不是“真实机器人上 force 更懂材质”。
3. **contact 的 tactile/audio 与 force 同源**：event 口径上 tactile/audio 1.000、force 0.923；因此本套件无法验证“真实传感器下 force 权威”。这是 R0 contact “一致”但 event 口径 gate 反而 0.923 的原因。
4. **二值化**：distance 的 exact-4 只在 near 帧、用 routed 关系通道计算；material 只做 hard/soft 二分类；occlusion 的“可见”是两物体都可见的合取。没有做多类/多标签。
5. **样本量**：6 seeds（2 train / 1 cal / 3 test）；contact event test 只有 12 个 GT 事件，event F1 饱和；frame-level 更有统计量，但仍不是大规模 benchmark。
6. **test 一次**：所有阈值/校准只在 train/cal 上选；test 只报告。R2 的 known 相关多为 `—`，因为 known R 在同配置内无方差，不是“校准失败”。
7. **abstention 未执行**：主 gate 的 `tau_w=0`，R3 报告 coverage=1.0；R5 的冲突弃权是手动扫描 `tau_d` 的诊断，不是默认策略。
8. **LOTO 用 uniform prior**：这是故意不给 held-out task 的声明 A；失败说明“任务先验不可自动迁移”，不等于“declared task 路由失败”。
9. **固定 fusion 的负结果未复现**：本套件 frame-level contact 上 fixed uniform/logistic 不差于 gate；原始 C2 的“force 支配”是 event-level、且 C2 force+geometry logistic 有负 geometry 系数的特定模型。不能把本报告的 contact 结论外推到 C2。
10. **延迟测量是 Python gate 的纯计算**（0.036–0.728 ms/帧），不含感知/IO；真实系统的 5 ms 预算还要加上通道提取。

---

## 11. 复现

```powershell
# 全量（重建缓存 + R0–R4b/R6）
python -u -m pss.eval.scripts.run_task_routing_bench `
  --out eval/results/task_routing --jobs 12 --stages all --rebuild

# 只重跑阶段（复用缓存）
python -u -m pss.eval.scripts.run_task_routing_bench `
  --out eval/results/task_routing --stages all

# 只跑投票对照
python -u -m pss.eval.scripts.run_task_routing_bench `
  --out eval/results/task_routing --stages r4b

# 测试
python -m pytest tests/test_task_routing.py tests/test_voting.py -q -m "not slow"
python -m pytest tests/test_task_routing.py -q -m slow
```

产物：

- `eval/results/task_routing/rows.json`：138 个 pair-series 的 scores / y / known+online R / relation。
- `r0.json`–`r6.json`、`r4b.json`：每阶段完整结果（含阈值、校准、每任务表、R5 tau_d 扫描、投票对照）。
- `summary.json`：所有阶段的合并。
- `TASK_ROUTING_REPORT.md`：脚本自动生成的简表。
- 本文件：人工报告与判定。

---

## 12. 新建 / 修改文件

- `pss/routing/__init__.py`（新建）
- `pss/routing/model.py`（新建）：TaskSpec / AuthorityPrior / TaskScenario / RouteDecision。
- `pss/routing/channels.py`（新建）：任务条件化通道 extractor（contact/distance/material/occlusion）。
- `pss/routing/scenarios.py`（新建）：MuJoCo 四任务套件。
- `pss/routing/reliability.py`（新建）：known / online `R_c`。
- `pss/routing/gate.py`（新建）：`A/T/b/R -> w`、校准、final Platt、abstain。
- `pss/routing/vote.py`（新建）：uniform / median / reliability 三种多专家投票。
- `pss/routing/layer.py`（新建）：`VotingLayer`（默认）与 `TaskRoutingLayer`（opt-in）的 PSS 集成。
- `pss/eval/task_routing_preregistration.py`（新建）：预注册 bar 与 H 判定。
- `pss/eval/scripts/run_task_routing_bench.py`（新建）：R0–R6 + R4b runner。
- `tests/test_task_routing.py`（新建）：快测 + 2 个 slow 场景测试。
- `tests/test_voting.py`（新建）：投票与 `VotingLayer` 测试。
- `docs/experiments/PSS-TaskRouting-Report.md`（本文件）。
- `eval/results/task_routing/`（结果）。

未修改 C0–C5、评测指标、数据划分或 `pss/eval/metrics/`。

---

## 13. R4b：投票 vs 路由（2026-11-29 补跑）

### 13.1 对照表（test F1）

| task | 任务内 best vote | 任务内 gate | LOTO best vote | LOTO gate | LOTO best single | LOCO best vote | LOCO gate | LOCO best single |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| contact | vote_uniform 0.763 | 0.770 | **raw_vote_median 0.745** | 0.602 | 0.760 | **vote_uniform 0.508** | 0.440 | 0.554 |
| distance | vote_uniform 1.000 | 1.000 | vote_reliability 1.000 | 1.000 | 1.000 | vote_uniform 1.000 | 1.000 | 1.000 |
| material | vote_uniform 1.000 | 1.000 | **raw_vote_uniform 0.324** | 0.250 | 1.000 | vote_uniform 1.000 | 1.000 | 1.000 |
| occlusion | vote_uniform 1.000 | 1.000 | vote_uniform 1.000 | 1.000 | 1.000 | vote_uniform 1.000 | 1.000 | 1.000 |

`raw_` 是未校准的原始分数投票；其余是每通道 1D logistic 校准后的投票。`LOTO` 的校准在另外三个任务的 train 上拟合。

### 13.2 判定

- **声明的默认投票（calibrated uniform）不输 gate 的 LOTO**：contact 0.647 vs 0.602（+0.045）、material 0.250 vs 0.250（打平）、distance 0.986 vs 1.000（−0.014，在 0.02 容差内）、occlusion 1.000 vs 1.000。`vote_not_worse_than_gate_loto = True`。
- **在 test 上挑最好的投票臂（oracle 选择，仅诊断）更高**：contact `raw_vote_median` 0.745、material `raw_vote_uniform` 0.324；`oracle_vote_beats_gate_loto = True`。这个数字不能直接用来选默认，因为是在 test 上挑的。
- **任务内代价很小**：contact 0.763 vs gate 0.770（−0.007），其余三个任务打平。这支持把默认切到投票。
- **但投票没有通过 LOTO bar**：contact 0.647 vs best single 0.760（−0.113）、material 0.250 vs 1.000（−0.750）；`R4b_pass_loto = False`。说明剩余瓶颈是**跨任务校准/特征迁移**，不是投票规则本身。
- **LOCO contact 仍失败**：vote_uniform 0.508 vs best single 0.554（−0.046），gate 0.440。高延迟条件下两个方案都不够；`R4b_pass_loco = False`。
- **raw vs calibrated**：contact LOTO 最好的是 `raw_vote_median` 0.745，material LOTO 最好的是 `raw_vote_uniform` 0.324；但 raw median 在 material 任务内只有 0.667（calibrated 1.000）。所以默认仍用**校准后投票**，raw 作为分布漂移时的备选。
- **reliability-weighted vote 不默认**：contact 任务内 0.644，低于 uniform/median 0.763；R2 里 contact geometry、material tactile 的 R 还是反相关的。

### 13.3 默认决策

- **默认路径：`VotingLayer` + calibrated uniform vote**（`DEFAULT_FUSION="vote"`，`DEFAULT_VOTE_MODE="uniform"`）。
  - 选 uniform 而不是 median：任务内相同；material LOCO 是 1.000 vs median 0.667；contact LOTO 只低 0.011（0.647 vs 0.658）。uniform 更稳。
  - `vote_median` 保留为 fallback（抗单个撒谎专家）；`vote_reliability` 保留为实验臂。
- **`AuthorityGate` 保留 opt-in**，不删；只在“任务已知 + 只有一个通道有信息”时作为对照/诊断。
- **下一步不是继续换投票规则**，而是修 material 的跨任务校准（任务无关校准、分位数归一化、或直接在部署时用 declared task 的 train 数据重拟合），以及 contact high_delay 的条件感知可靠性。

---

## 14. 一句话

**R3 的 `task_gate` 在四个任务上都不低于 cal 选出的最佳单通道，预注册全过、`H_GO`；但这不是“路由修复了固定融合”——本套件里固定 fusion 本来就不差，contact event 口径上 gate 还因为压掉 near-oracle 的 tactile/audio 而略输。R4b 补跑进一步显示：声明的 calibrated uniform vote 在 LOTO 上不输 gate（contact 0.647 vs 0.602；distance 0.986 vs 1.000；material 0.250 打平），任务内只差 0.007，所以默认切到 calibrated uniform vote，gate 降为 opt-in。但投票也没有通过 LOTO bar（contact 0.647 vs 0.760；material 0.250 vs 1.000），说明真正要修的是跨任务校准迁移，不是投票规则。**
