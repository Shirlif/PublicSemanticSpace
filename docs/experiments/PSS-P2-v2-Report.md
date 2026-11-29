# PSS P2 v2 实验报告

> 日期：2026-11-30
> 状态：正式实验报告（mechanism-only）
> 数据：`bundles/p2_sim_v2/`、`bundles/p2_s4_v2/`、`bundles/p2_detected/`、`bundles/p2_tiers/`
> 冻结：`reports/experiments/p2_v2/FREEZE-p2v2.json`、`reports/experiments/closure/FREEZE-W2.json`
> Claim 边界：**不新增 claim；`capability=0` 不变**

---

## 摘要

我们在 33 个已有仿真 episode 上，用同一套检测流回放 PSS 的四个运行时变体（`full` / `no_memory` / `no_entity` / `no_relations`），并补充了检测、噪声档、记忆压力、关系 OOD 与 fault 矩阵。核心结果：

1. 在 19 个 valid bundle 上，实体层消融复现为 `full 1.000 / no_memory 0.827 / no_entity 0.270`；
2. 在 10 个 seed 的遮挡数据上，`full 1.000 / no_memory 0.602 / no_entity 0.011`，`full − no_memory = 0.398`（95% CI [0.396, 0.400]）；
3. 关闭关系层不改变身份 retention（1.000 vs 1.000），但 `relations_n` 从 **170** 降到 **0**；
4. 新记忆压力数据（LHS 5 布局）上，`full − no_memory = 0.127`（95% CI [0.042, 0.212]），但只有 **3/5** 布局有效；
5. 关系 F1 在 5 个布局上都是 **1.000**，但这是 oracle 几何的同义反复，不构成泛化证据；
6. 检测补全把 valid 从 19 提到 **33/33**，且不需要重跑 Isaac。

这些结果支持“状态层机制在仿真回放上可测量”，不支持能力级、真实感知、sim2real 或 G2 多相机结论。

---

## Abstract

We replay 33 existing simulation episodes through four PSS runtime variants and add detection completion, noise tiers, memory-stress layouts, relation-OOD seeds, and a fault matrix. On 19 valid bundles, identity retention is 1.000 (full), 0.827 (no_memory), and 0.270 (no_entity). On 10 occlusion seeds, the gap widens to 1.000 vs 0.602 vs 0.011. Disabling the relation layer leaves identity retention unchanged (1.000 vs 1.000) while `relations_n` drops from 170 to 0. A new memory-stress layout set yields a mean gap of 0.127 (95% CI [0.042, 0.212]) but only 3 of 5 layouts are effective. Relation F1 is 1.000 across five layouts, but predicted and ground-truth relations share the same oracle geometry, so this is a plumbing check rather than generalization evidence. All results are mechanism-only; `capability = 0`.

---

## 1. 研究问题

P2 只回答三个问题：

1. **实体层**：持久实体槽在遮挡/漏帧下是否真的比“漏帧即丢”和“每帧新 ID”更稳？
2. **关系层**：关闭关系层会不会影响身份？关系读数是否能独立开关？
3. **数据/工具**：这些结论在补检测、噪声、fault、不同 seed 布局下是否可复现？

不回答：能力级比较、真实传感器、sim2real、G2 多相机、SOTA。

---

## 2. 数据与协议

### 2.1 数据

| 数据 | 内容 | 用途 |
|---|---|---|
| `bundles/dev` | 33 个原始 episode；19 个 valid | 基线 |
| `bundles/p2_detected` | 14 个零信号 bundle 补 oracle 检测 | 检测补全 |
| `bundles/p2_tiers` | 3 档噪声 × `s1_occlusion_20` 3 seeds + camera 1 | 噪声档 |
| `bundles/p2_sim_v2` | 10 seeds s1 + 5 seeds s6 LHS + 5 seeds s3 LHS | v2 主数据 |
| `bundles/p2_s4_v2` | 11 faults，带 provenance | fault 矩阵 |

### 2.2 变体

| variant | 架构 |
|---|---|
| `full` | 持久实体层 + `RelationFactLayer` |
| `no_memory` | 漏一帧即丢 track |
| `no_entity` | 每帧新 ID |
| `no_relations` | `NullRelationLayer` |

所有变体只换 runtime；检测流、seed、bundle 不变。

### 2.3 指标

| 指标 | 定义 |
|---|---|
| `id_retention` | 每个 GT 身份最常匹配 track 的占比，按 GT 平均 |
| `id_switches` | 相邻帧 track 变化的平均次数 |
| `reappearance_rate` | 遮挡后重新出现的身份保持率 |
| `relations_n` | 当前帧 `state.relations` 的累计条数 |
| `facts_n` | TMS facts 条数（符号关系不自动进 TMS，预期为 0） |

### 2.4 valid 规则与统计

- **预注册**：`full` 的 `id_retention > 0.5` 才算 valid；
- 主聚合：valid bundle 上按 bundle 配对；
- 置信区间：bundle-level 10,000 次 bootstrap，percentile 95% CI，seed 0；
- 多 seed 组：给 per-seed 表和 mean ± range/CI；n=5 不做 p 值。

### 2.5 Provenance

v2 的 31 个 manifest 全部包含：

- `pss_commit`；
- `pss_dirty`；
- `pss_dirty_key_files`；
- `source_sha256`（6 个关键文件）。

旧 s4 bundle 的 `pss_commit=0d9f40b` 不包含 `run_s4.py` / `skills.py`，标为 `legacy-unreproducible`。

---

## 3. 结果

### 3.1 检测补全

14 个零信号 bundle 的 `obs_detections` 为 0 行。补 oracle 检测后：

| 项 | 结果 |
|---|---|
| 补检测 bundle | 14/14 全部 >0 行 |
| valid | 14/14；与原 19 合并 **33/33** |
| `s1_occlusion` | full 1.000 / no_memory 0.608 / no_entity 0.011，与 `_oracle` 兄弟一致 |
| `s1_camera_motion` | full 1.000 / no_memory 0.546 / no_entity 0.014，与 `_oracle` 一致 |
| s4 11 faults | full 全 1.000；task_success 与原始 manifest 一致 |

补检测是 oracle，不是真实感知。

### 3.2 实体基线（19 valid）

| variant | retention | 95% CI |
|---|---:|---|
| full | **1.000** | [1.000, 1.000] |
| no_memory | **0.827** | [0.740, 0.912] |
| no_entity | **0.270** | [0.109, 0.475] |
| no_relations | 1.000 | [1.000, 1.000] |

配对差值：

| 对比 | Δ | 95% CI |
|---|---:|---|
| full − no_memory | +0.173 | [+0.087, +0.260] |
| full − no_entity | +0.730 | [+0.526, +0.889] |
| full − no_relations | 0.000 | [0.000, 0.000] |

合并 33 个 valid（原 19 + 补检测 14）：

| variant | 合并 33 |
|---|---:|
| full | 1.000 |
| no_memory | 0.875 |
| no_entity | 0.181 |
| no_relations | 1.000 |

合并值比 19 个低，是因为补检测的 14 个多是“简单数据”，`no_memory` 本身就有 0.940；不是新效应。

### 3.3 遮挡专项（10 seeds）

| variant | retention | 95% CI |
|---|---:|---|
| full | **1.000** | [1.000, 1.000] |
| no_memory | **0.602** | [0.600, 0.604] |
| no_relations | 1.000 | [1.000, 1.000] |

`full − no_memory = 0.398`，95% CI **[0.396, 0.400]**；per-seed 0.393–0.404。  
这是当前最强的记忆消融证据。

### 3.4 新记忆压力布局（LHS，5 seeds）

| seed | full | no_memory | Δ |
|---|---:|---:|---:|
| seed0 | 1.000 | 0.788 | 0.212 |
| seed1 | 1.000 | 1.000 | 0.000 |
| seed2 | 1.000 | 1.000 | 0.000 |
| seed3 | 1.000 | 0.788 | 0.212 |
| seed4 | 1.000 | 0.788 | 0.212 |

- mean Δ **0.127**，95% CI **[0.042, 0.212]**；
- **只有 3/5 布局有效**；
- 无效布局的原因是：遮挡板只把杯子遮到部分可见（最低 0.44 / 0.11），oracle 检测器 `min_visibility=0.001` 仍然出框 → 检测没有缺失 → `no_memory` 没有触发条件。

### 3.5 关系层（`s3_relations_ood_lhs`，5 seeds）

| variant | retention | relations mean |
|---|---:|---:|
| full | 1.000 | **170.00** |
| no_memory | 1.000 | 170.00 |
| no_entity | 0.020 | 3551.00 |
| no_relations | 1.000 | **0.00** |

关系 F1：

| seed | TP | FP | FN | F1 |
|---|---:|---:|---:|---:|
| seed0 | 8700 | 0 | 0 | 1.000 |
| seed1 | 8700 | 0 | 0 | 1.000 |
| seed2 | 8100 | 0 | 0 | 1.000 |
| seed3 | 8500 | 0 | 0 | 1.000 |
| seed4 | 8200 | 0 | 0 | 1.000 |

TP 不同说明布局不同；F1=1.0 是因为预测关系与 GT 关系由同一几何算出——**同义反复**，不是学习/泛化证据。  
`no_entity` 的 3551 是每帧新 ID 导致的关系对膨胀，不做结论。

### 3.6 噪声档

| tier | full | no_memory | no_relations | full − no_memory |
|---|---:|---:|---:|---:|
| low | 1.000 | 0.636 | 1.000 | +0.364 |
| mid | 1.000 | 0.725 | 1.000 | +0.275 |
| high | 1.000 | 0.815 | 1.000 | +0.185 |

- 三个 bar 都过（det >0；full 不变；差距 ≥0.10；no_relations=0）；
- **full 三档都是 1.000**，说明这组噪声没有打破 oracle 外观关联；
- `no_memory` 随噪声升高反而变好（0.636→0.725→0.815），不是单调变差；不能写成鲁棒性曲线。

### 3.7 Fault 矩阵（11 faults，v2）

| fault | task success | manifest faults | events | full | no_memory | no_entity |
|---|---|---:|---:|---:|---:|---:|
| none | True | 0 | 0 | 1.000 | 1.000 | 0.077 |
| base_disturb | True | 1 | 1 | 1.000 | 1.000 | 0.077 |
| camera_dropout | True | 1 | 1 | 1.000 | 1.000 | 0.077 |
| grasp_slip | True | 1 | 1 | 1.000 | 1.000 | 0.077 |
| joint_limit | True | 1 | 1 | 1.000 | 1.000 | 0.077 |
| lighting_shock | True | 1 | 1 | 1.000 | 1.000 | 0.077 |
| object_relocate | True | 1 | 1 | 1.000 | 1.000 | 0.038 |
| object_remove | False | 1 | 1 | 1.000 | 1.000 | 0.016 |
| occlusion_insert | False | 1 | 1 | 1.000 | 1.000 | 0.067 |
| path_blocked | True | 1 | 1 | 1.000 | 1.000 | 0.077 |
| twin_swap | True | 1 | 1 | 1.000 | 1.000 | 0.056 |

- 事件/计数 11/11 一致；`grasp_slip` 从 2 条事件修成 1 条；
- `object_remove` 失败是预期（物体被移走）；
- `occlusion_insert` 当前确定性 false（两次 169 steps）；旧 true 不可复现（provenance 缺陷）；
- 短 episode 的 `no_memory=1.000` 只说明没有漏帧压力，不说明记忆无效。

---

## 4. 解释

### 4.1 能支持的

1. **实体层是有效杠杆**：在遮挡/漏帧数据上，持久实体槽把 retention 从 0.602 拉到 1.000；
2. **身份层不可替代**：每帧新 ID 在遮挡数据上掉到 0.011；
3. **关系层与身份层可分离**：关关系层，身份 1.000 不变，关系读数 170→0；
4. **补检测是可行工程路径**：14 个零信号 bundle 不用重跑 Isaac，补 oracle 检测即可用；
5. **provenance 可修**：v2 31/31 manifest 带代码哈希，旧 bundle 的不可复现问题被定位。

### 4.2 不能支持的

1. 不能说 PSS “更强”或“具备能力”——没有竞争基线，`capability=0`；
2. 不能说“真实感知”——检测是 oracle/GT boxes；
3. 不能说“关系泛化”——F1=1.0 是同义反复；
4. 不能说“所有布局都有记忆收益”——只有 3/5；
5. 不能说“抗噪”——full 在三档噪声下都是 1.000；
6. 不能说“G2 多相机/sim2real”——没有真实传感器。

---

## 5. 有效性威胁

| 威胁 | 影响 | 处理 |
|---|---|---|
| oracle 检测 | 高估感知可用性 | 所有结论标 mechanism-only |
| 关系同义反复 | 高估关系能力 | 只报“接线/对齐正确”，不报泛化 |
| fixed seed 假多 seed | 高估统计证据 | 改用 LHS；fixed 版只作 pipeline 复现 |
| LHS 遮挡不彻底 | 2/5 布局无效 | 已诊断；后续用 detection dropout 或 full occlusion |
| 短 episode | s4 不验证记忆 | s4 只报任务/事件 |
| 旧 bundle 不可复现 | 旧 success 不可用 | v2 重跑 + provenance |
| 单 seed 多 | 不能做 seed 级统计 | 只做 bundle-level bootstrap |

---

## 6. 可 / 不可声称

### 可以

1. 在 10 个 seed 的遮挡回放上，`full` 的 `id_retention=1.000`，`no_memory=0.602`，`no_entity=0.011`；
2. 关闭关系层不改变身份 retention，但 `relations_n` 从 170 降到 0；
3. 14 个零检测 bundle 补 oracle 检测后可用，valid 从 19 提到 33/33；
4. v2 的 31 个 manifest 带 provenance，指标与 v1 一致。

### 不可以

1. ❌ PSS 提升感知/识别精度；
2. ❌ PSS 具备 capability；
3. ❌ 关系层具备泛化能力；
4. ❌ 记忆收益在所有布局上都成立；
5. ❌ 具备抗噪能力；
6. ❌ sim2real / 真实传感器 / G2 多相机。

---

## 7. 可直接放进论文的 Results 段落（中文草稿）

> 在 10 个 seed 的遮挡跟踪回放上，完整 PSS 的 ID retention 为 1.000；去掉持久记忆（`no_memory`）后降到 0.602（95% CI [0.600, 0.604]），每帧重新分配 ID（`no_entity`）后降到 0.011。关闭关系层不改变身份 retention（1.000 vs 1.000），但 `relations_n` 从 170 降为 0，说明实体层与关系层可以独立消融。上述结果来自 oracle 检测回放，属于机制级证据，不构成能力级或真实传感器结论。

> A new memory-stress layout set yields a mean `full − no_memory` gap of 0.127 (95% CI [0.042, 0.212]), but only 3 of 5 layouts are effective; the remaining two retain detections under partial occlusion, so the memoryless runtime is not stressed.

---

## 8. 复现

```bash
# 实体 + 关系
python -m pss.eval.scripts.run_gap_l2_memory \
  --root bundles/p2_sim_v2/dev/s1_occlusion_20 \
  --out reports/experiments/p2_v2/s1_occlusion_20 \
  --variants full,no_memory,no_relations

# 关系 F1
python -m pss.eval.scripts.run_relation_eval \
  --root bundles/p2_sim_v2/dev/s3_relations_ood_lhs \
  --out reports/experiments/p2_v2/relations

# fault
python -m pss.eval.scripts.run_gap_l2_memory \
  --root bundles/p2_s4_v2/s4_g1_pick_place \
  --out reports/experiments/p2_v2/s4_faults

# 测试
python -m pytest tests/test_relation_replay.py tests/test_provenance.py -q
```

---

## 9. 附录：关键产物

| 产物 | 路径 |
|---|---|
| 检测补全 | `reports/experiments/p2_detected/` |
| 噪声档 | `reports/experiments/p2_tiers/` |
| 关系 | `reports/experiments/p2_relations/` |
| fault | `reports/experiments/p2_faults/` |
| v2 | `reports/experiments/p2_v2/` |
| 收口 | `docs/experiments/PSS-W2-Closure.md` |
| 冻结 | `reports/experiments/p2_v2/FREEZE-p2v2.json` |
