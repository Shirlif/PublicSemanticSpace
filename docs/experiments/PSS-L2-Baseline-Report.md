# PSS L2 基线报告（Path 1：现有 bundle replay）

> 日期：2026-11-29
> 状态：D3 冻结完成（baseline v1）；预注册计划见 `docs/plans/PSS-L2-基线实验计划.md`
> P2 v2 正式报告：`docs/experiments/PSS-P2-v2-Report.md`
> 输入：`bundles/dev`，33 个 episode，19 个 valid
> commit：`440d6a2`；Python 3.13.7
> 产物：`reports/experiments/l2_baseline/{metrics.json,baseline.csv,bootstrap.json,s4_task_events.csv,REPORT.md,zero_signal_audit.md}`

---

## 0. 一句话

**在 19 个 valid bundle 上，PSS 的实体层消融复现为 `full 1.000 / no_memory 0.827 / no_entity 0.270`；关系层对照为 `full relations_n=170 / no_relations=0`，身份保持不变。结论是机制级（mechanism-only），不是 capability。**

---

## 1. 范围

- 只 replay 已有 bundle，不跑 Isaac、不新增 seed、不改 bundle。
- 33 个 episode 中 19 个 valid（`full` 的 `id_retention > 0.5`）；14 个零信号，原因见 §7。
- 机器人/场景是 G1/桌面，不是 G2；不含 sim2real、真实传感器、相机/RTX 新数据。
- `capability=0` 不变；不新增 `notes/claims.json` 条目。

---

## 2. 聚合结果（19 个 valid bundle）

| variant | mean | bootstrap 95% CI |
|---|---:|---|
| full | **1.000** | [1.000, 1.000] |
| no_memory | **0.827** | [0.740, 0.912] |
| no_entity | **0.270** | [0.109, 0.475] |
| no_relations | 1.000 | [1.000, 1.000] |

配对差值（同一 bundle 内）：

| 对比 | mean Δ | 95% CI |
|---|---:|---|
| full − no_memory | **+0.173** | [+0.087, +0.260] |
| full − no_entity | **+0.730** | [+0.526, +0.889] |
| full − no_relations | 0.000 | [0.000, 0.000] |

方法与 `reports/claim_gaps/l2_memory_all/REPORT.md` 一致：bundle-level 10,000 次 bootstrap，percentile CI，seed 0。

**读法**：full 与 no_memory 的 CI 不重叠于 0；full 与 no_entity 的差距更大。no_relations 对身份没有影响，符合预期。

---

## 3. 分组拆解

| group | n | full | no_memory | no_entity | no_relations |
|---|---:|---:|---:|---:|---:|
| `s1_occlusion_20` | 5 | 1.000 | **0.602** | **0.011** | 1.000 |
| `s1_occlusion_oracle` | 1 | 1.000 | **0.608** | **0.011** | 1.000 |
| `s1_occlusion_real` | 1 | 1.000 | 1.000 | 1.000 | 1.000 |
| `s1_occlusion_noisy` | 1 | 1.000 | 0.920 | 0.854 | 1.000 |
| `s1_camera_oracle` | 1 | 1.000 | **0.546** | **0.014** | 1.000 |
| `s1_camera_real` | 1 | 1.000 | 1.000 | 1.000 | 1.000 |
| `s1_hard` | 1 | 1.000 | 1.000 | 1.000 | 1.000 |
| `s2_twins` | 1 | 1.000 | 1.000 | 1.000 | 1.000 |
| `s2_twins_oracle` | 1 | 1.000 | **0.629** | **0.011** | 1.000 |
| `s3_relations_ood` | 1 | 1.000 | 1.000 | 0.020 | 1.000 |
| `s6_memory` | 5 | 1.000 | 1.000 | 0.033 | 1.000 |

**异质性**：
- 记忆消融的效应主要由 `s1_occlusion_20`、`s1_occlusion_oracle`、`s1_camera_oracle`、`s2_twins_oracle` 驱动；
- `*_real`、`s1_hard`、`s2_twins`、`s6_memory`、`s3_relations_ood` 上 `no_memory` 仍为 1.000——这些 bundle 没有“漏帧后重认”的压力；
- `s1_occlusion_noisy` 上 `no_memory` 0.920、`no_entity` 0.854，噪声让实体消融的差距变小，不能外推为“噪声下架构更稳”。

**结论**：聚合值 0.827 不能单独引用；必须同时给分组表。

---

## 4. 多 seed / 多 episode

### 4.1 `s1_occlusion_20`（5 seeds）

| seed | full | no_memory | no_entity | no_relations |
|---|---:|---:|---:|---:|
| seed0 | 1.000 | 0.599 | 0.011 | 1.000 |
| seed1 | 1.000 | 0.599 | 0.011 | 1.000 |
| seed2 | 1.000 | 0.596 | 0.011 | 1.000 |
| seed3 | 1.000 | 0.607 | 0.011 | 1.000 |
| seed4 | 1.000 | 0.606 | 0.011 | 1.000 |

seed 间很稳：`no_memory` 0.596–0.607，`no_entity` 0.011。这是当前最强的记忆消融证据。

### 4.2 `s6_memory`（5 episodes）

| episode | full | no_memory | no_entity | no_relations |
|---|---:|---:|---:|---:|
| ep0–ep4 | 1.000 | 1.000 | 0.033 | 1.000 |

`s6_memory` 没有区分 `no_memory`：这组数据不适合验证记忆层，只能验证 `no_entity`。不要把它当记忆证据。

---

## 5. 关系层（`s3_relations_ood`）

| variant | ID retention | switches | relations mean |
|---|---:|---:|---:|
| full | 1.000 | 0.00 | **170.00** |
| no_memory | 1.000 | 0.00 | 170.00 |
| no_entity | 0.020 | 49.00 | 3551.00 |
| no_relations | 1.000 | 0.00 | **0.00** |

- `full` 与 `no_relations` 的身份保持都是 1.000：关系层不影响身份；
- `no_relations` 的关系读数归零：对照成立；
- `no_entity` 的 3551 是“每帧新 ID → 关系对累积膨胀”的伪影，不做结论；
- `relations_n` 是累计 `state.relations` 条数，不是每帧新增。

---

## 6. `s4_g1_pick_place`：只做任务/事件诊断

11 个 fault 变体的 `obs_detections` 都是 0 行，**不能做身份指标**。任务结果如下：

| fault | obs frames | actions | events | task success |
|---|---:|---:|---:|---|
| `none` | 13 | 4 | 1 | true |
| `base_disturb` | 13 | 4 | 2 | true |
| `camera_dropout` | 13 | 4 | 2 | true |
| `grasp_slip` | 13 | 4 | 3 | true |
| `joint_limit` | 13 | 4 | 2 | true |
| `lighting_shock` | 13 | 4 | 2 | true |
| `occlusion_insert` | 13 | 4 | 2 | true |
| `path_blocked` | 13 | 4 | 2 | true |
| `twin_swap` | 18 | 4 | 2 | true |
| `object_relocate` | 26 | 4 | 2 | true |
| `object_remove` | 49 | 3 | 2 | **false** |

- 10/11 fault 任务成功；`object_remove` 失败；
- 事件只有 `fault_injected` 和 `task_end`；
- 这些结果只能说明“任务执行/事件记录”，不能说明实体层。

---

## 7. 零信号审计

14/33 episode 的 `obs_detections.parquet` 为 **0 行**：

| 组 | 现象 | 对照 |
|---|---|---|
| `s1_occlusion` | 0 行 | 同 spec 的 `s1_occlusion_oracle` 372 行 / 4 ids |
| `s1_camera_motion` | 0 行 | 同 spec 的 `s1_camera_oracle` 301 行 / 4 ids |
| `g1_load` | 0 行 | 装配冒烟，1 个 GT id |
| `s4_g1_pick_place` | 11 faults 全 0 行 | GT 2 ids；只做 task/events |

**不是 replay/runtime bug**，是这些 bundle 没有写检测流。valid 规则正确；要补这些组的身份指标，走 P2 重新生成带检测的 bundle。详见 `reports/experiments/l2_baseline/zero_signal_audit.md`。

---

## 8. 预注册 bar 判定

| # | Bar | 实测 | 判定 |
|---|---|---|---|
| B1 | valid = 19 | 19/33 | ✅ |
| B2 | 复现 `l2_memory_all` | 1.000 / 0.827 / 0.270 | ✅（差 0.000） |
| B3 | full > no_memory > no_entity | 1.000 > 0.827 > 0.270 | ✅ |
| B4 | no_entity switches > full | 47.47 > 0.00 | ✅ |
| B5 | s3 关系接线 | 170 vs 0 | ✅ |
| B6 | 关系层不改身份 | 1.000 vs 1.000 | ✅ |
| B7 | detector 不是主杠杆 | 1.000 vs 1.000 | ✅ |
| H6 | 零信号可解释 | 14/14 为空检测 | ✅ |

---

## 9. 边界

1. **没有新 seed**：19 个 valid bundle，多数单 seed；结论是机制级，不是 capability。
2. **bundle 与代码有 commit 漂移**：bundle 由 Isaac 5.1 和旧 `pss_commit` 生成；replay 用当前代码。B2 的 ±0.01 就是抓这个漂移。
3. **oracle 检测器主导**：只有 `s1_camera_*` 一对 oracle/real；B7 只能做一个窄对照。
4. **`s6_memory` 不区分 no_memory**：不能当记忆证据；记忆证据主要在 `s1_occlusion_20`。
5. **`s4` 没有检测流**：只报任务/事件，不进身份聚合。
6. **`facts_n` 为 0 是预期**：符号关系进 `state.relations`，不是 TMS facts；关系读数看 `relations_n`。
7. **`relations_n` 是累计值**：`no_entity` 会膨胀；不做跨 variant 的绝对值比较。
8. **没有相机/RTX 新数据**：G2 全感官仍被平台限制；P1 只消费已有 bundle。

---

## 10. 复现

```bash
# 全量
python -m pss.eval.scripts.run_gap_l2_memory \
  --root bundles/dev --out reports/experiments/l2_baseline

# 分组
python -m pss.eval.scripts.run_gap_l2_memory \
  --root bundles/dev/s1_occlusion_20 --out reports/experiments/l2_baseline/s1_occlusion_20
python -m pss.eval.scripts.run_gap_l2_memory \
  --root bundles/dev/s6_memory --out reports/experiments/l2_baseline/s6_memory
python -m pss.eval.scripts.run_gap_l2_memory \
  --root bundles/dev/s3_relations_ood --out reports/experiments/l2_baseline/s3_relations_ood

# 回归
python -m pytest tests/test_relation_replay.py tests/test_deadline_guard.py tests/test_gt_firewall.py -q
```

---

## 11. D3 冻结与 P2 优先级

- baseline 已冻结：`reports/experiments/l2_baseline/FREEZE.json` / `FREEZE.md`，记录 15 个输出、6 个代码文件、33 个输入 manifest 的 sha256，以及 git HEAD `440d6a2`（工作区含未提交修改，已按文件哈希记录）。
- **P2 preflight**：把 `s1_occlusion` 复制到 `_external/p2_preflight`，执行 `pss detect --tier oracle` → **372 行 / 100 step / 4 ids**；replay 得到 **full 1.000 / no_memory 0.608 / no_entity 0.011**，与 `s1_occlusion_oracle` 一致。
- 因此 P2 第一优先是 **P2-0 检测补全**（分钟级、CPU、不跑 Isaac），而不是重跑仿真；14 个零信号 bundle 可以先用 oracle 检测补齐。
- 详细优先级、bar 与停止规则见 `docs/plans/PSS-P2-数据生成优先级.md`。
- **P2-3（新 seeds/记忆压力）** 需要原生 Isaac 5.1；先跑一条 `pss sim run` preflight，失败则阻塞，不伪造数据。
- **P3 adapters / G2 全感官** 仍按原计划；G2 需要 Linux/云 GPU。
