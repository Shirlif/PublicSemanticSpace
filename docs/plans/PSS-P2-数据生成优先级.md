# PSS P2 数据生成优先级（检测补全 + 原生 Isaac）

> 日期：2026-11-29
> 状态：预注册；基于 D1/D2 baseline 与 P2 preflight
> 合并任务计划（含 P3）：`docs/plans/PSS-P2-P3-任务计划.md`
> 前置：`docs/plans/PSS-L2-基线实验计划.md`、`docs/experiments/PSS-L2-Baseline-Report.md`、`reports/experiments/l2_baseline/FREEZE.json`
> 原则：先补检测（分钟级、CPU），再生成新数据（小时–天级、GPU）；不改冻结的 `bundles/dev`

---

## 0. 一句话

**14 个零信号 bundle 不是 runtime bug，而是 `obs_detections.parquet` 为 0 行；`pss detect --tier oracle` 可以在不跑 Isaac 的情况下把它补齐。因此 P2 的第一步不是“重跑仿真”，而是“检测补全”。**

---

## 1. P2 preflight（已做）

把 `bundles/dev/s1_occlusion/16ea9f38/seed0` 复制到 `_external/p2_preflight/s1_occlusion_seed0`，执行：

```bash
python -m pss detect _external/p2_preflight/s1_occlusion_seed0 --tier oracle
```

结果：

| 项 | 值 |
|---|---|
| 检测行数 | **372**（与 `s1_occlusion_oracle` 一致） |
| step 数 | 100 |
| 身份数 | 4 |
| replay full | **1.000** |
| replay no_memory | **0.608** |
| replay no_entity | **0.011** |
| no_relations | 1.000 / relations 0 |

说明：
- 补检测后，`s1_occlusion` 从 0 信号变成有效的记忆消融 bundle；
- 不需要 Isaac，只需要 GT + `pss detect`；
- 仍是 oracle 检测，机制级，不是真实感知。

---

## 2. 优先级

| 顺序 | 任务 | 为什么现在做 | 成本 | 依赖 |
|---:|---|---|---|---|
| **P2-0** | 检测补全（oracle） | 14/33 bundle 因此可用；分钟级 | ~10 分钟 CPU | 无 |
| **P2-1** | 检测档位（noisy / frozen_real） | 在补全数据上做噪声/检测器对照 | ~30 分钟 CPU/GPU | P2-0 |
| **P2-2** | 关系正确性指标 | 当前 `relations_n` 只是计数，不是正确率 | ~1 天代码 | 无（s3 已有） |
| **P2-3** | 新 seeds / 记忆压力 | `s6_memory` 不区分 `no_memory`，需要新数据 | ~1–2 天 GPU | Isaac 可用 |
| **P2-4** | fault 矩阵 + 审计 | s4 补检测后可做任务/审计诊断 | ~半天 | P2-0 |

---

## 3. P2-0：检测补全（oracle）

### 3.1 范围

14 个零信号 bundle：

- `s1_occlusion/16ea9f38/seed0`
- `s1_camera_motion/b4bb5f0e/seed0`
- `g1_load/76a1659b/seed0`
- `s4_g1_pick_place/fbfcc066/*/seed0`（11 个 fault）

### 3.2 步骤

```bash
# 1) 复制，不修改冻结的 bundles/dev
mkdir -p bundles/p2_detected
# 逐个复制上述 14 个 bundle 到 bundles/p2_detected/<group>/<spec_prefix>/<seed or fault>/

# 2) 补 oracle 检测
python -m pss detect bundles/p2_detected/<bundle> --tier oracle

# 3) 重跑 replay
python -m pss.eval.scripts.run_gap_l2_memory \
  --root bundles/p2_detected \
  --out reports/experiments/p2_detected \
  --title "P2-0: oracle detection completion"
```

### 3.3 预注册 bar

| # | Bar | 失败动作 |
|---|---|---|
| C1 | 每个补全 bundle 的 `obs_detections` 行数 > 0 | 停，查 `detect_oracle` 的 GT/visibility |
| C2 | valid bundle 数 ≥ 28 / 33 | 停在 28 以下，逐个审计 |
| C3 | `s1_occlusion` / `s1_camera_motion` 的 full retention > 0.5 | 停，检查检测与 GT 的对齐 |
| C4 | `s1_occlusion` 的 full/no_memory/no_entity 与 `_oracle` 兄弟差 ≤ 0.05 | 超过则说明补全路径与既有 oracle 不一致 |
| C5 | `s4` 每个 fault 的 full retention > 0.5 | 若短 episode 无信号，标 `short_episode` 并排除 |
| C6 | 任务结果不因补检测改变（`task_success` 与 bundle manifest 一致） | 若改变，停，查 detect 是否改了状态 |

### 3.4 停止规则

- 如果 `s1_occlusion` 补检测后仍是 0 行：不是数据问题，是 `detect_oracle` 的输入/可见性过滤问题，先修；
- 如果 valid < 28：不进入 P2-1，先审计为什么仍有零信号；
- 不允许把补全后的数据称为“真实感知”；它是 oracle。

---

## 4. P2-1：检测档位（noisy / frozen_real）

### 4.1 范围

在 P2-0 的 `bundles/p2_detected` 上：

- `s1_occlusion_20`（5 seeds）与 `s1_camera_motion`（1）做 `noisy`；
- 噪声档：`noise_profile` 三档（低/中/高），每档 3 seeds；
- 若 GroundingDINO 权重可用，再做 `frozen_real`，与 `_oracle` 配对。

### 4.2 命令

```bash
python -m pss detect bundles/p2_detected/<bundle> --tier noisy \
  --noise-profile '{"dropout":0.1,"jitter":0.02}' --seed 0
```

### 4.3 预注册 bar

| # | Bar |
|---|---|
| D1 | 每个噪声档的 `obs_detections` 行数 > 0 |
| D2 | full retention 随噪声档单调不升（允许 ±0.02 波动） |
| D3 | `full − no_memory` 在至少两档 ≥ 0.10 |
| D4 | `no_relations` 的 `relations_n == 0`，身份不变 |

### 4.4 停止规则

- 若噪声档之间无差异，说明噪声强度不够或数据太简单，报告后不继续加档；
- 若 `full − no_memory` 全部 < 0.05，说明噪声把记忆信号抹平，不能当“更鲁棒”的证据。

---

## 5. P2-2：关系正确性指标

### 5.1 问题

当前 `relations_n` 只数“有多少条关系”，不判断“关系对不对”。`gt.parquet` 有 `relations` 列，`pred_relations.parquet` 有 `subj/pred/obj`；两者可以算 precision/recall/F1。

### 5.2 实现

新增脚本 `pss/eval/scripts/run_relation_eval.py`（或扩展 `run_gap_l2_memory.py`）：

- 对每个 bundle，按 `step` 对齐 `pred_relations` 与 `gt.relations`；
- 解析 `gt.relations` 的字符串格式；
- 计算 micro/macro precision、recall、F1；
- 按 predicate 拆分（`left_of` / `right_of` / …）；
- 输出 `relations_eval.json` + `REPORT.md`。

### 5.3 预注册 bar

| # | Bar |
|---|---|
| E1 | s3 上 macro F1 ≥ 0.90（in-distribution） |
| E2 | `no_relations` 的 F1 = 0（对照） |
| E3 | OOD predicate 单独报告，不混进主 F1 |
| E4 | 每个 predicate 的 support ≥ 20，否则标 `low_support` |

### 5.3 停止规则

- 若 `gt.relations` 与 `pred_relations` 的 step 对不齐，先修对齐，不报 F1；
- 若某 predicate 的 support < 20，只报 support，不报 F1。

---

## 6. P2-3：新 seeds / 记忆压力（Path 2）

### 6.1 前置

```bash
python -m pss sim run specs/s1_occlusion.yaml \
  --episodes 1 --seed 0 --device dev \
  --out _external/p2_sim_preflight
```

如果这一步跑不起来，P2-3 阻塞，不要继续；转到 P3 或检测档位。

### 6.2 目标

- `s1_occlusion_20`：扩展到 10 seeds（现有 5）；
- `s6_memory`：新增 occlusion/gap 版本，让 `no_memory` 真正掉点；
- `s3_relations_ood`：3–5 seeds + 新 predicate 组合。

### 6.3 预注册 bar

| # | Bar |
|---|---|
| F1 | `full − no_memory` ≥ 0.10，3 seeds 的配对 CI 不含 0 |
| F2 | `s6_memory` 新版本上 `full − no_memory` ≥ 0.10；否则该组不算记忆证据 |
| F3 | `s3` 新 seeds 的 relation F1 与 D1 一致（±0.05） |

### 6.4 停止规则

- 新 spec 若在 3 seeds 上仍不区分 `no_memory`，停止该 spec，不扩 seed；
- Isaac preflight 失败，P2-3 整段阻塞，不伪造数据。

---

## 7. P2-4：fault 矩阵 + 审计

### 7.1 范围

P2-0 补检测后的 `s4_g1_pick_place` 11 faults：

- replay 4 variants；
- 报告 full retention、task success、events、replans/rollback（若有）。

### 7.2 预注册 bar

| # | Bar |
|---|---|
| G1 | 每个 fault 的 full retention > 0.5（否则标 `short_episode`） |
| G2 | 补检测不改变 task_success（与 manifest 一致） |
| G3 | fault 事件与 manifest 的 `faults_injected` 一致 |

### 7.3 停止规则

- 若短 episode 没有身份信号，只报 task/events，不报 retention；
- 若补检测改变了 task_success，停，查 detect 是否动了状态。

---

## 8. 顺序与预算

| 顺序 | 任务 | 预算 | 产物 |
|---:|---|---|---|
| 1 | P2-0 检测补全 | 10 分钟 CPU | `bundles/p2_detected`, `reports/experiments/p2_detected` |
| 2 | P2-1 噪声/检测器档位 | 30 分钟 CPU/GPU | `reports/experiments/p2_tiers` |
| 3 | P2-2 关系正确性 | 1 天代码 | `run_relation_eval.py`, `relations_eval.json` |
| 4 | P2-4 fault 矩阵 | 半天 | `reports/experiments/p2_faults` |
| 5 | P2-3 新 seeds/记忆压力 | 1–2 天 GPU | `bundles/p2_sim` |

---

## 9. 明确不做

- 不改 `bundles/dev`（已冻结）；
- 不把补检测后的 oracle 数据称为“真实感知”；
- 不声称 capability、sim2real、G2 多相机；
- 不在 P2-3 preflight 失败时伪造数据；
- 不为好看改 bar。

---

## 10. 决策

**建议先做 P2-0**：它最便宜、证据最直接、能把 14 个零信号 bundle 变成可用的机制数据。P2-0 通过后，再决定 P2-1（噪声档）还是 P2-2（关系正确性）。
