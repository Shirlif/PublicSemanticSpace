# PSS 状态层基线实验计划（Path 1：现有 bundle replay）

> 日期：2026-11-29
> 状态：D3 冻结完成（baseline v1）；P2 见 `docs/plans/PSS-P2-数据生成优先级.md`
> 目的：不跑仿真、不新增数据，用 `bundles/dev` 建立 PSS 状态层消融的 baseline 和回归闸门
> 关联：`docs/plans/PSS-G2-仿真环境.md`、`pss/detect/replay.py`、`pss/detect/session_replay.py`、`tests/test_relation_replay.py`

---

## 0. 一句话

**用 33 个已有 episode（19 个有效）复现并扩展 `full / no_memory / no_entity / no_relations` 的实体与关系指标，回答“现有数据能支撑哪些机制结论、不能支撑哪些”，并为后续 Path 2 新数据生成提供回归闸门。**

---

## 1. 背景与为什么是 Path 1

原始目标是“让 PSS 低成本适配不同场景和感官设备，帮助具身智能更快迭代”。G2/Genie Sim 的相机路径被平台卡住（Docker Desktop 只有 CUDA、没有 Vulkan；没有 Linux/3090 Ti 条件）。因此当前分两条：

| 路径 | 内容 | 状态 |
|---|---|---|
| **Path 1** | replay `bundles/dev` 里已有的原生 Isaac 数据 | ✅ 工具链已跑通 |
| **Path 2** | 用原生 Isaac 5.1 现场生成新 bundle | ✅ 可用，尚未开始 |
| **G2 全感官** | Genie Sim + 相机/LiDAR | ❌ 需要 Linux/云 GPU |

**P1 是 P2 的前提**：没有稳定的 replay baseline，新数据的结果无法判断是架构变化还是 pipeline 漂移。

---

## 2. 数据清单

`bundles/dev` 共 **33 个 episode**；按预注册规则“`full` 的 `id_retention > 0.5` 才算 valid”，**19 个有效、14 个零身份信号**。

| group | spec | episodes | detector | obs frames | full retention | 用途 |
|---|---|---:|---|---:|---:|---|
| `s1_occlusion_20` | `s1_occlusion_20_v1` | 5 seeds | oracle | 100 | 1.000 | **主队列**（多 seed） |
| `s6_memory` | `s6_memory_v1` | 5 eps | oracle | 30 | 1.000 | **主队列**（长时程记忆） |
| `s1_occlusion_oracle` | `s1_occlusion_v1` | 1 | oracle | 100 | 1.000 | 遮挡 oracle 对照 |
| `s1_occlusion_real` | `s1_occlusion_v1` | 1 | frozen_real | 100 | 1.000 | 遮挡 real 对照 |
| `s1_occlusion_noisy` | `s1_occlusion_v1` | 1 | noisy | 100 | 1.000 | 噪声档 |
| `s1_camera_oracle` | `s1_camera_motion_v1` | 1 | oracle | 100 | 1.000 | 相机 oracle 对照 |
| `s1_camera_real` | `s1_camera_motion_v1` | 1 | frozen_real | 100 | 1.000 | 相机 real 对照 |
| `s1_hard` | `s1_hard_v1` | 1 | frozen_real | 100 | 1.000 | 困难检测 |
| `s2_twins` | `s2_twins_v1` | 1 | frozen_real | 100 | 1.000 | 孪生体 |
| `s2_twins_oracle` | `s2_twins_v1` | 1 | oracle | 100 | 1.000 | 孪生体 oracle |
| `s3_relations_ood` | `s3_relations_ood_v1` | 1 | oracle | 50 | 1.000 | **关系层主队列** |
| `s1_occlusion` | `s1_occlusion_v1` | 1 | oracle | 100 | 0.000 | 零信号，需诊断 |
| `s1_camera_motion` | `s1_camera_motion_v1` | 1 | oracle | 100 | 0.000 | 零信号，需诊断 |
| `g1_load` | `g1_load_v1` | 1 | oracle | 10 | 0.000 | 装配冒烟，排除 |
| `s4_g1_pick_place` | `s4_g1_pick_place_v1` | 11 faults | oracle | 13–49 | 0.000 | **只做任务/事件诊断，不做身份指标** |

**有效合计**：5 + 5 + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 1 = **19**。
**零信号合计**：1 + 1 + 1 + 11 = **14**。

> 零信号不等于“数据坏了”。`s4_g1_pick_place` 的 11 个 fault 是短 episode（13–49 帧），没有持续跟踪信号；`g1_load` 是装配冒烟；`s1_occlusion` / `s1_camera_motion` 需要 P1 里单独查原因（detections 为空？GT 与 detection 不同步？）。

---

## 3. 假设

| # | 假设 | 判定 |
|---|---|---|
| **H1** | replay pipeline 能复现既有报告的有效 bundle 聚合值 | 与 `reports/claim_gaps/l2_memory_all/REPORT.md` 的 `full 1.000 / no_memory 0.827 / no_entity 0.270` 逐项差 ≤ 0.01 |
| **H2** | 方向性：`full > no_memory > no_entity` | 三个均值单调；`no_entity` 的 `id_switches` 显著高于 `full` |
| **H3** | 关系层对照：`full` 的 `relations_n > 0`，`no_relations == 0`，身份不变 | `s3_relations_ood` 上 `full ≥ 1`、`no_relations == 0`；两者 `id_retention` 差 ≤ 0.02 |
| **H4** | detector tier 不是当前差异的主要杠杆 | `s1_camera_oracle` 与 `s1_camera_real` 的 `full` retention 差 ≤ 0.05；若超过，分层报告 |
| **H5** | 消融真的生效 | `no_entity` 的 `id_switches > full`；否则 ablation 未激活 |
| **H6** | 零信号 bundle 可解释 | 每个零信号 group 给出原因；无法解释的标 `invalid_bundle` 并在报告中列出 |

> **重要**：H1 的数字在写计划前已经由既有报告和 `reports/toolcheck/` 产生。P1 的定位是**工具链复现/回归**，不是新 claim；±0.01 是 pipeline 一致性容差，不是事后追认的科学阈值。
>
> **报告口径**：`reports/claim_gaps/l2_memory/REPORT.md` 是 9-bundle 子集（full 0.889）；19-bundle 全量在 `reports/claim_gaps/l2_memory_all/REPORT.md`（full 1.000 / no_memory 0.827 / no_entity 0.270）。P1 以 19-bundle 全量为准。

---

## 4. 变体

只跑 4 个，全部通过 `build_runtime(variant)` 切换，**不改 bundle、不改检测流**：

| variant | 架构 | 预期 |
|---|---|---|
| `full` | 持久实体层 + RelationFactLayer | 基准 |
| `no_memory` | 漏帧即丢 track | retention 下降，switches 上升 |
| `no_entity` | 每帧新 ID | retention 崩，switches 爆 |
| `no_relations` | `NullRelationLayer` | retention 不变，`relations_n == 0` |

后续可选（不在 P1）：`no_active_set`、`no_uncertainty`、`no_audit`、`flat_context`。

---

## 5. 指标

### 5.1 主指标

| 指标 | 定义 | 方向 |
|---|---|---|
| `id_retention` | 每个 GT 身份最常匹配 track 的占比，按 GT 平均 | max |
| `id_switches` | 每个 GT 身份相邻帧 track 变化的平均次数 | min |
| `reappearance_rate` | 遮挡后重新出现的身份保持率 | max |

### 5.2 关系与成本

| 指标 | 定义 | 备注 |
|---|---|---|
| `relations_n` | 当前帧 `state.relations` 的累计条数 | 新增；累积值，不是每帧新增 |
| `facts_n` | TMS facts 条数 | 符号关系不自动进 TMS，预期为 0 |
| `entities_n` | 当前 track 数 | 诊断 |
| `latency_p95_ms` | 每帧 ingest 的 p95 | 成本 |
| `relation_rows` | replay 写出的 `pred_relations` 行数 | 数据侧完整性 |

### 5.3 valid 规则

**预注册**：`full` 的 `id_retention > 0.5` 才算 valid。零信号 bundle 不参与主聚合，但必须逐组解释；不允许看到结果后再改阈值。

### 5.4 统计

- 主分析：19 个 valid bundle 上按 bundle 配对的 variant 差值（同一 bundle 的 `full` vs `no_memory` vs `no_entity`）。
- 聚合：均值 + 对 bundle 做 bootstrap 95% CI（重采样单位是 bundle，不是帧）。
- 多 seed 组（`s1_occlusion_20` 5 seeds、`s6_memory` 5 eps）：给 per-seed/episode 表和 mean ± range；n=5 不做 p 值。
- 报告 effect size（Δ retention、Δ switches），不只报显著性。
- 分组报告：遮挡、相机、困难、孪生、关系、记忆；`s4` 只报任务结果/事件，不报身份。

---

## 6. 运行方式

### 6.1 全量 baseline

```bash
python -m pss.eval.scripts.run_gap_l2_memory \
  --root bundles/dev \
  --out reports/experiments/l2_baseline \
  --title "PSS L2 baseline (Path 1: bundle replay)"
```

输出：`metrics.json`（含每 bundle × variant 行）、`REPORT.md`。

### 6.2 分组运行

```bash
python -m pss.eval.scripts.run_gap_l2_memory \
  --root bundles/dev/s1_occlusion_20 \
  --out reports/experiments/l2_baseline/s1_occlusion_20

python -m pss.eval.scripts.run_gap_l2_memory \
  --root bundles/dev/s6_memory \
  --out reports/experiments/l2_baseline/s6_memory

python -m pss.eval.scripts.run_gap_l2_memory \
  --root bundles/dev/s3_relations_ood \
  --out reports/experiments/l2_baseline/s3_relations_ood
```

### 6.3 CSV 导出（P1 新增脚本）

`metrics.json["rows"]` 展平为 `baseline.csv`，一行一个 `bundle × variant`，字段：

```text
bundle, group, variant, id_retention, id_switches, reappearance_rate,
slot_purity, facts_mean, relations_mean, latency_p95_ms, valid
```

### 6.4 回归测试

```bash
python -m pytest tests/test_relation_replay.py tests/test_deadline_guard.py tests/test_gt_firewall.py -q
```

---

## 7. 预注册 bar 与停止规则

| # | Bar | 失败动作 |
|---|---|---|
| B1 | valid bundle 数 == 19 | <15 停止，查 bundle 清单/过滤规则 |
| B2 | `full / no_memory / no_entity` 与既有报告逐项差 ≤ 0.01 | 停止，审计 replay/scoring，不进入 P2 |
| B3 | `full > no_memory > no_entity` | 停止，查 ablation 是否真的切换 |
| B4 | `no_entity` switches > `full` switches | 停止，ablation 未激活 |
| B5 | `s3` 上 `full.relations_n ≥ 1` 且 `no_relations.relations_n == 0` | 停止，relation 接线回归 |
| B6 | `s3` 上 `full` 与 `no_relations` 的 retention 差 ≤ 0.02 | 若超过，关系层影响了身份，需单独分析 |
| B7 | `s1_camera_oracle` vs `s1_camera_real` 的 `full` retention 差 ≤ 0.05 | 若超过，detector 是杠杆，后续必须分层 |

**不允许**：看到结果后改阈值、删零信号 group、把 `no_entity` 的 `relations_n` 膨胀当结论。

---

## 8. 产物

| 产物 | 路径 |
|---|---|
| 机器可读指标 | `reports/experiments/l2_baseline/metrics.json` |
| 人读报告 | `reports/experiments/l2_baseline/REPORT.md` |
| 展平表 | `reports/experiments/l2_baseline/baseline.csv` |
| 研究纪要 | `docs/experiments/PSS-L2-Baseline-Report.md` |
| 回归测试 | `tests/test_relation_replay.py`（已存在） |
| claim 变更 | **无**；不新增 `notes/claims.json` 条目 |

---

## 9. 风险与边界

1. **没有新 seed**：19 个 valid bundle、多数单 seed。结论只能是 mechanism-only，不是 capability。
2. **commit 漂移**：bundle 由 Isaac 5.1 和旧 `pss_commit` 生成；replay 用当前代码。H1 的 ±0.01 就是用来抓这种漂移。
3. **oracle 主导**：大多数 bundle 是 oracle 检测器；只有 `s1_camera_*` 一对 oracle/real，H4 只能做一个窄对照。
4. **`s4_g1_pick_place` 没有身份信号**：11 个 fault 只能做任务成功/事件诊断，不能拿 retention 说事。
5. **`facts_n` 预期为 0**：符号关系写 `state.relations`，不自动进 TMS facts；P1 用 `relations_n`，不把 `facts_n=0` 当失败。
6. **`relations_n` 是累积值**：`no_entity` 因为每帧新 ID 会把关系对数量放大；报告里必须注明，不做跨 variant 的绝对值比较。
7. **没有相机/RTX 新数据**：Vulkan 限制仍在；P1 只消费已有 bundle，不解决 G2 全感官。
8. **不声称**：sim2real、capability、真实传感器、G2 多相机。

---

## 10. 时间表

| 天 | 任务 | 完成判据 |
|---|---|---|
| D1 | 跑 33×4；核对 19 valid；逐项对比既有报告；诊断 4 个零信号 group | H1、H6 有结论；B1–B4 通过 |
| D2 | 分组拆解（遮挡 5 seeds、记忆 5 eps、s3 关系、s4 任务诊断）；bootstrap CI；CSV | 报告表齐全；B5–B7 有结论 |
| D3 | 写 `PSS-L2-Baseline-Report.md`；冻结 baseline；决定是否进 P2 | 报告评审通过；baseline 冻结 |

---

## 11. 后续（P2 / P3 详细计划）

- **P2**：先检测补全（P2-A，无需 Isaac），再档位/关系正确性（P2-B），最后新 seeds/记忆压力（P2-C，需原生 Isaac）。
- **P3**：`SensorManifest` + adapter（RGB-D、关节、接触、LiDAR、tactile/audio 接口），校准闸门与一致性测试。
- **G2 全感官**：只有拿到 Linux/云 GPU 才做；否则不进入。
- 详细任务、依赖、bar 与预算见 `docs/plans/PSS-P2-P3-任务计划.md`。

---

## 12. 复现清单

```bash
# 1) 全量
python -m pss.eval.scripts.run_gap_l2_memory \
  --root bundles/dev --out reports/experiments/l2_baseline

# 2) 分组
python -m pss.eval.scripts.run_gap_l2_memory \
  --root bundles/dev/s1_occlusion_20 --out reports/experiments/l2_baseline/s1_occlusion_20
python -m pss.eval.scripts.run_gap_l2_memory \
  --root bundles/dev/s6_memory --out reports/experiments/l2_baseline/s6_memory
python -m pss.eval.scripts.run_gap_l2_memory \
  --root bundles/dev/s3_relations_ood --out reports/experiments/l2_baseline/s3_relations_ood

# 3) 回归
python -m pytest tests/test_relation_replay.py tests/test_deadline_guard.py tests/test_gt_firewall.py -q
```

---

## 13. 决策记录

| 决策 | 理由 |
|---|---|
| 只跑 4 个 variant | P1 目标是 baseline 和关系对照；`no_uncertainty/no_audit` 留到 P2 |
| valid 规则 `full retention > 0.5` | 零信号 bundle 没有可消融的身份信号；规则先于结果 |
| 主聚合按 bundle 配对 | 同一 bundle 的 variant 差值是唯一干净的因果对照 |
| 不把 `facts_n` 当关系指标 | 符号关系进 `state.relations`，不是 TMS facts；`relations_n` 才是关系层读数 |
| 不新增 claim | 没有新 seed、没有独立通道；capability 仍为 0 |
