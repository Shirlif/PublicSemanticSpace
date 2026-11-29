# PSS P2 / P3 任务计划

> 日期：2026-11-29
> 状态：预注册 → W1/W2 已收口（2026-11-30）；执行状态见 §12
> 前置：`docs/plans/PSS-L2-基线实验计划.md`、`docs/experiments/PSS-L2-Baseline-Report.md`、`reports/experiments/l2_baseline/FREEZE.json`
> 关联：`docs/plans/PSS-P2-数据生成优先级.md`、`docs/plans/PSS-G2-传感器清单.md`、`docs/experiments/PSS-W2-Closure.md`

---

## 0. 一句话

**P2 先“补数据”（检测补全、档位、关系正确性），再“生新数据”（原生 Isaac）；P3 做“适配层”（SensorManifest + adapter），让 PSS 能低成本接不同平台，而不是要求平台改成 PSS 的样子。**

---

## 1. 对原计划的修正

原 §11 写的是：

> P2：用 Path 2（原生 Isaac 5.1）生成缺失条件……

D3 的 preflight 证明：**14 个零信号 bundle 的 `obs_detections` 是 0 行，不是 runtime 问题；`pss detect --tier oracle` 几分钟就能补齐，不需要跑 Isaac。** 所以 P2 拆成两段：

| 段 | 内容 | 是否需要 Isaac |
|---|---|---|
| **P2-A** | 检测补全（oracle） | ❌ 不需要 |
| **P2-B** | 档位（noisy/real）、关系正确性、fault 诊断 | ❌ 不需要 |
| **P2-C** | 新 seeds、记忆压力、relation OOD、新噪声 | ✅ 需要原生 Isaac 5.1 |

P3 与 P2-A/B 可并行，不依赖 GPU。

---

## 2. 原则

1. **P2 不修改 `bundles/dev`**：baseline 已冻结（`FREEZE.json`）；新数据写到 `bundles/p2_detected/`、`bundles/p2_sim/`。
2. **补检测仍是 oracle**：它能验证实体/关系机制，但不是真实感知，不升级 claim。
3. **P3 的 manifest 是描述性的，不是规范性的**：先记录“平台有什么”，再由 adapter 搬运；缺模态标 `unavailable`，不要求平台改数据。
4. **P3 不碰 PSS 核心**：新增 `pss/sensors/`，不改 `pss/runtime/` 的语义；适配层失败时回退到现有 bundle 路径。
5. **所有新结论仍是 mechanism-only**：`capability=0`；不新增 `notes/claims.json` 条目。

---

## 3. P2-A：检测补全（最高优先，~0.5 天）

| ID | 任务 | 依赖 | 产物 | 验收 |
|---|---|---|---|---|
| P2-A1 | 把 14 个零信号 bundle 复制到 `bundles/p2_detected/` | 无 | 14 个 bundle 副本 | 原 `bundles/dev` 未被修改（hash 不变） |
| P2-A2 | 每个副本跑 `python -m pss detect <bundle> --tier oracle` | A1 | `obs_detections.parquet` | 每个 bundle det rows > 0 |
| P2-A3 | 重跑 `run_gap_l2_memory --root bundles/p2_detected` | A2 | `reports/experiments/p2_detected/` | valid ≥ 28/33；`s1_occlusion`/`s1_camera_motion` full > 0.5 |
| P2-A4 | 与 `_oracle` 兄弟对照 | A3 | 对照表 | `s1_occlusion` 的 full/no_memory/no_entity 与 `s1_occlusion_oracle` 差 ≤ 0.05 |
| P2-A5 | 冻结 `p2_detected` v1 | A3 | `FREEZE-p2a.json` | 记录输入/输出 hash |

**预注册 bar（C1–C6）**：

| # | Bar | 失败动作 |
|---|---|---|
| C1 | 14 个副本 det rows > 0 | 停，查 `detect_oracle` 的 GT/visibility |
| C2 | valid ≥ 28/33 | 不进入 P2-B |
| C3 | `s1_occlusion` / `s1_camera_motion` full > 0.5 | 停，查检测与 GT 对齐 |
| C4 | 与 `_oracle` 兄弟差 ≤ 0.05 | 停，查补全路径是否一致 |
| C5 | `s4` 每个 fault full > 0.5 或标 `short_episode` | 短 episode 不进 retention 聚合 |
| C6 | `task_success` 与 manifest 一致 | 停，查 detect 是否动了状态 |

**停止规则**：C1/C2 失败即停；不允许把 oracle 补全说成“真实感知”。

---

## 4. P2-B：档位、关系正确性、fault（~2 天，CPU）

### 4.1 P2-B1 噪声档

| ID | 任务 | 依赖 | 产物 | 验收 |
|---|---|---|---|---|
| P2-B1 | 在 `p2_detected` 的 `s1_occlusion_20`（5 seeds）和 `s1_camera_motion` 上跑 `--tier noisy`，3 档 × 3 seeds | P2-A | `bundles/p2_tiers/` | D1–D4 |

**Bar（D1–D4）**：

| # | Bar |
|---|---|
| D1 | 每档 det rows > 0 |
| D2 | full retention 随噪声档单调不升（±0.02 容差） |
| D3 | `full − no_memory` 在至少两档 ≥ 0.10 |
| D4 | `no_relations` 的 `relations_n == 0`，身份不变 |

### 4.2 P2-B2 frozen_real 对照（可选）

| ID | 任务 | 依赖 | 产物 | 验收 |
|---|---|---|---|---|
| P2-B2 | 若 GroundingDINO 权重可用，对 `s1_occlusion_20` 跑 `--tier frozen_real`，与 oracle 配对 | P2-B1 | `bundles/p2_real/` | 同一 seed 的 oracle/real 配对；retention 差 ≤ 0.05 或分层报告 |

### 4.3 P2-B3 关系正确性（~1 天代码）

**问题**：当前 `relations_n` 只数条数，不判断对错；`gt.parquet.relations` 里有真值。

| ID | 任务 | 依赖 | 产物 | 验收 |
|---|---|---|---|---|
| P2-B3a | 新增 `pss/eval/scripts/run_relation_eval.py`：按 step 对齐 `pred_relations` 与 `gt.relations`，算 micro/macro P/R/F1 | 无 | 脚本 | 能在 `s3` 上跑通 |
| P2-B3b | 按 predicate 拆分；support < 20 标 `low_support` | B3a | `relations_eval.json` | 每个 predicate 有 support/P/R/F1 |
| P2-B3c | 接进 `run_gap_l2_memory` 或独立报告 | B3a | 报告 | `no_relations` 的 F1=0 |

**Bar（E1–E4）**：

| # | Bar |
|---|---|
| E1 | `s3` macro F1 ≥ 0.90（in-distribution） |
| E2 | `no_relations` 的 runtime `relations_n = 0`（已有）；`pred_relations` 仍非空，因为几何计算独立于 runtime 变体 |
| E3 | OOD predicate 单独报告，不混进主 F1 |
| E4 | support < 20 的 predicate 只报 support，不报 F1 |

### 4.4 P2-B4 fault 矩阵（~0.5 天）

| ID | 任务 | 依赖 | 产物 | 验收 |
|---|---|---|---|---|
| P2-B4 | 对 P2-A 补检测后的 11 个 s4 fault 跑 4 variants；报 retention、task success、events、审计 | P2-A | `reports/experiments/p2_faults/` | G1–G3 |

**Bar（G1–G3）**：

| # | Bar |
|---|---|
| G1 | 每个 fault full > 0.5（否则标 `short_episode`） |
| G2 | 补检测不改变 `task_success` |
| G3 | `fault_injected` 事件数与 manifest 一致 |

---

## 5. P2-C：新数据（需要原生 Isaac 5.1，~1–2 天 GPU）

### 5.1 前置闸门

| ID | 任务 | 产物 | 验收 |
|---|---|---|---|
| P2-C0 | `python -m pss sim run specs/s1_occlusion.yaml --episodes 1 --seed 0 --device dev --out _external/p2_sim_preflight` | 1 个新 bundle | 跑通；`obs_frames`/`gt` 非空；Isaac 5.1 可用。**注意：`sim run` 不写检测，必须再跑 `pss detect --tier oracle`。** |

**C0 失败 → P2-C 整段阻塞**，不伪造数据；转 P3 或 P2-B。

### 5.2 任务

| ID | 任务 | 依赖 | 产物 | 验收 |
|---|---|---|---|---|
| P2-C1 | `s1_occlusion_20` 扩到 10 seeds | C0 | `bundles/p2_sim/s1_occlusion_20/` | F1 |
| P2-C2 | 新记忆压力 spec（`s6_memory_occlusion`）：遮挡/漏帧必须让 `no_memory` 掉点 | C0 | spec + 5 seeds | F2 |
| P2-C3 | `s3_relations_ood` 3–5 seeds + 新 predicate 组合 | C0 | `bundles/p2_sim/s3_relations_ood/` | F3 |
| P2-C4 | （可选）camera noise 在 Isaac 内做，而非后处理 | C0 | spec + bundle | D1–D4 同口径 |

**Bar（F1–F3）**：

| # | Bar |
|---|---|
| F1 | `full − no_memory` ≥ 0.10，3 seeds 配对 CI 不含 0 |
| F2 | 新 `s6_memory_occlusion` 上 `full − no_memory` ≥ 0.10；否则该组不算记忆证据 |
| F3 | 新 `s3` seeds 的 relation F1 与 D1 差 ≤ 0.05 |

---

## 6. P3：适配层（~1–2 周，CPU）

### 6.1 设计原则

- **描述性 manifest**：记录平台**有什么**（模态、字段、形状、单位、坐标系、频率、标定、provenance、fidelity），不要求平台满足 PSS 的 modality contract。
- **adapter 只做搬运**：字段映射、单位/坐标系转换；不做“缺模态补齐”，缺就标 `unavailable`。
- **不碰 PSS 核心**：新增 `pss/sensors/`，现有 `pss/contracts/`、`pss/runtime/` 语义不变。
- **一致性测试**：同一 bundle 走 adapter 与走 native 路径，指标差 ≤ 0.01。

### 6.2 任务

| ID | 任务 | 依赖 | 产物 | 验收 |
|---|---|---|---|---|
| P3-0 | `SensorManifest` schema：source/platform/robot/modality/native_key/shape/dtype/unit/frame/rate_hz/calibration_ref/provenance/fidelity/available | 无 | `pss/sensors/manifest.py` + `contracts/sensor_manifests/*.yaml` | schema 校验通过；3 份 catalog |
| P3-1 | Adapter 协议 + registry：`SensorAdapter.read(bundle/manifest) -> Observation/State` | P3-0 | `pss/sensors/registry.py` | 可注册/发现 adapter |
| P3-2 | RGB-D adapter：内参/外参、image/depth ref → detector/encoder 路径 | P3-1 | `pss/sensors/adapters/vision.py` | 与 native 路径指标差 ≤ 0.01 |
| P3-3 | Proprio adapter：joint q/qd/tau、IMU/PVA、pose → runtime state / bundle 字段 | P3-1 | `pss/sensors/adapters/proprio.py` | 字段填充；无回归 |
| P3-4 | Contact adapter：`/contact_states` → facts/relations / bundle `contact_points`、`net_force_n` | P3-1 | `pss/sensors/adapters/contact.py` | contact 事件指标与 native 一致 |
| P3-5 | LiDAR adapter：点云 → 几何/关系层（voxel/ray-cast） | P3-1 | `pss/sensors/adapters/lidar.py` | 合成点云能产出关系 facts；缺失时不崩 |
| P3-6 | Tactile / Audio adapter 接口（G2 仿真没有，先接口 + `unavailable`） | P3-1 | `pss/sensors/adapters/{tactile,audio}.py` | 缺模态标 `unavailable`，不报错 |
| P3-7 | 校准闸门（A6）：manifest 必须有 `calibration_ref`；未校准专家拒绝入网 | P3-0/P3-1 | `pss/sensors/calibration.py` | 未校准 → 拒绝；有校准 → 通过 |
| P3-8 | 一致性测试 + onboarding checklist | P3-2/P3-3/P3-4 | `tests/test_sensor_manifest.py`、`tests/test_adapter_conformance.py` | 新平台 = manifest + adapter + 1 bundle，≤1 天接入 |
| P3-9 | 集成对比：同一 bundle 走 adapter vs native，指标差 ≤ 0.01 | P3-2/P3-3/P3-4 | `reports/experiments/p3_conformance/` | 通过 |

### 6.3 P3 预注册 bar

| # | Bar |
|---|---|
| H1 | 3 份 manifest（PSS native Isaac / Genie Sim G2 / real robot template）通过 schema 校验 |
| H2 | RGB-D / proprio / contact adapter 的 replay 指标与 native 路径差 ≤ 0.01 |
| H3 | 缺模态（G2 的 tactile/audio）标 `unavailable`，不抛异常、不伪造 |
| H4 | 未校准专家被 `calibration_ref` 闸门拒绝 |
| H5 | 新平台接入只需 manifest + adapter + 1 bundle；PSS 核心零修改 |

---

## 7. 顺序、依赖与预算

```text
P2-A（检测补全） ──> P2-B1（噪声档） ──> P2-B2（real 对照）
      │                 │
      ├──> P2-B3（关系 F1，独立）
      └──> P2-B4（fault 矩阵）

P2-C0（Isaac 闸门） ──> P2-C1/C2/C3（新 seeds）

P3-0（manifest） ──> P3-1（registry） ──> P3-2/3/4/5/6 ──> P3-7/8/9
```

| 周 | P2 | P3 |
|---|---|---|
| W1 | P2-A（0.5d）、P2-B3（1d）、P2-B1（0.5d）、P2-B4（0.5d） | P3-0（0.5d）、P3-1（0.5d）、P3-2（1d） |
| W2 | P2-C0–C3（若 Isaac 可用，1–2d） | P3-3（1d）、P3-4（1d）、P3-5/6（1d）、P3-7/8（1.5d） |
| 之后 | 可选：更多 seeds / 新场景 | P3-9 集成报告 |

**预算**：
- P2-A/B：CPU，0 GPU，<1 天。
- P2-C：原生 Isaac 5.1 GPU，1–2 天；无 Docker/Vulkan 依赖。
- P3：CPU，1–2 周。
- G2：Linux/云 GPU，当前不做。

---

## 8. 产物

| 产物 | 路径 |
|---|---|
| 补检测数据 | `bundles/p2_detected/` |
| 噪声/real 档位 | `bundles/p2_tiers/`、`bundles/p2_real/` |
| 新 Isaac 数据 | `bundles/p2_sim/` |
| 实验报告 | `reports/experiments/p2_detected/`、`p2_tiers/`、`p2_relations/`、`p2_faults/`、`p2_sim/` |
| 适配层 | `pss/sensors/` |
| manifest catalog | `contracts/sensor_manifests/*.yaml` |
| 测试 | `tests/test_sensor_manifest.py`、`tests/test_adapter_conformance.py` |
| 文档 | 本文件 + `docs/experiments/PSS-P2-v2-Report.md`（执行后） |

---

## 9. 停止规则

1. P2-A 的 C1/C2 失败：停在补检测，不进 P2-B。
2. P2-C0 Isaac preflight 失败：P2-C 整段阻塞，不伪造数据；转 P3。
3. P3 adapter 与 native 指标差 > 0.01：修 adapter，不改 bar。
4. 缺模态：标 `unavailable`；不补齐、不伪造。
5. 不因结果好看而改阈值、删数据、改 valid 规则。

---

## 10. 明确不做

- 不改 `bundles/dev`（已冻结）。
- 不把 oracle 补检测称为“真实感知”。
- 不声称 capability / sim2real / G2 多相机。
- 不在 P2-C preflight 失败时生成假数据。
- 不要求其他平台改成 PSS 的 contract；P3 是适配，不是规范。

---

## 11. 建议的第一步

**P2-A1–A3**：复制 14 个零信号 bundle → `pss detect --tier oracle` → 重跑 replay。  
目标：valid 从 19/33 提升到 ≥28/33；`s1_occlusion` 与 `s1_camera_motion` 从 0 变成有效记忆消融数据。

---

## 12. 执行状态（2026-11-30）

> 本节是执行后回写，不改变原计划的预注册内容。

### 12.1 总表

| 任务 | 状态 | 证据 / 说明 |
|---|---|---|
| P2-A1 复制 14 个零信号 bundle | ✅ | `bundles/p2_detected/` |
| P2-A2 补 oracle 检测 | ✅ | 14/14 det >0 行（10–372） |
| P2-A3 重跑 replay | ✅ | 14/14 valid；合并 33/33 |
| P2-A4 与 `_oracle` 对照 | ✅ | `s1_occlusion` 1.000/0.608/0.011，逐项一致 |
| P2-A5 冻结 | ✅ | `reports/experiments/p2_detected/FREEZE-p2a.json` |
| P2-B1 噪声档 | ✅ | 3 档 × 3 seeds + camera；D1–D4 通过 |
| P2-B2 frozen_real 对照 | ⏭️ 可选，未做 | 只跑 oracle/noisy，没有 real 档配对 |
| P2-B3 关系正确性 | ✅ | `run_relation_eval.py`；s3 F1=1.000；E1–E4 通过 |
| P2-B4 fault 矩阵 | ✅ | 11 faults；G1–G3 通过（修复后事件/计数 11/11） |
| P2-C0 Isaac preflight | ✅ | 原生 Isaac 5.1 跑通；`sim run` 不写检测，需补 `pss detect` |
| P2-C1 10 seeds | ✅ | full 1.000 / no_memory 0.602，完全复现 |
| P2-C2 记忆压力 spec | ⚠️ 部分 | spec + 5 seeds；fixed 0.106；LHS 0.127，但只有 3/5 布局有效 |
| P2-C3 relation OOD | ⚠️ 部分 | 5 seeds、F1=1.000；**新 predicate 未加** |
| P2-C4 Isaac 内噪声 | ⏭️ 可选，未做 | 噪声档是后处理 `pss detect --tier noisy` |
| P3-0 SensorManifest | ✅ | 5 份 catalog（超出原计划 3 份） |
| P3-1 Adapter registry | ✅ | 注册/发现；自动过校准闸门 |
| P3-2 RGB-D adapter | ✅ | native vs adapter retention 差 0.000 |
| P3-3 Proprio adapter | ✅ | 字段级；q/qd/tau + ee_pose |
| P3-4 Contact adapter | ✅ | 字段级 + runtime 注入；24000 vs 24000 |
| P3-5 LiDAR adapter | ⚠️ 部分 | 接口 + 合成点云读取；**点云未接入关系层产出 facts** |
| P3-6 Tactile / Audio 接口 | ✅ | 缺失返回空；manifest 标不可用 |
| P3-7 校准闸门 | ✅ | real 字段未校准 → 拒绝；sim/oracle 豁免 |
| P3-8 conformance + checklist | ✅ | 外部 mock 平台 onboarding 通过，diff 0.000 |
| P3-9 集成对比 | ⚠️ 部分 | vision 有 0.000 指标对比；proprio/contact 仅字段级 |

### 12.2 Bar 判定

| Bar 组 | 状态 | 说明 |
|---|---|---|
| C1–C6 | ✅ | 检测补全全部通过 |
| D1–D4 | ✅ | 噪声档全部通过；full 三档都是 1.000 |
| E1–E4 | ✅ | 关系 F1=1.000；no_relations `relations_n=0`；per-predicate；low_support |
| G1–G3 | ✅ | 11 faults；G3 修复后 11/11 |
| F1 | ✅ | 10 seeds；full−no_memory=0.398，CI [0.396,0.400] |
| F2 | ✅ 但有 caveat | fixed 0.106；LHS 0.127；只有 3/5 布局有效 |
| F3 | ✅ 但有 caveat | 5 seeds F1=1.0；没有新 predicate |
| H1 | ✅ | 5 份 manifest 全部校验通过 |
| H2 | ⚠️ 部分 | 只有 vision 做了指标差 ≤0.01；proprio/contact 是字段级 |
| H3 | ✅ | 缺模态标 `unavailable`，不报错 |
| H4 | ✅ | 未校准 real expert 被拒 |
| H5 | ✅ | mock 新平台 = manifest + adapter + 1 bundle，核心零修改 |

### 12.3 完成度

| 类别 | 数量 |
|---|---:|
| 完整完成 | 18 |
| 部分完成 | 4（P2-C2、P2-C3、P3-5、P3-9） |
| 可选未做 | 2（P2-B2、P2-C4） |
| 核心项失败/未做 | 0 |

**结论**：核心计划已完成，没有“该做但没做”的核心项；4 个部分项需在报告里如实写成 caveat。

### 12.4 必须保留的 caveat

1. 检测是 oracle/GT boxes，不是真实感知；
2. 关系 F1=1.0 是同一几何的同义反复；
3. 记忆效应只覆盖 3/5 个 LHS 布局；
4. s4 短 episode 的 `no_memory=1.000` 不代表记忆无效；
5. 旧 s4 bundle 的 `pss_commit` 不含生成代码，旧 success 不可复现；
6. `occlusion_insert` 当前确定性 false；旧 true 不可复现；
7. P3 的 proprio/contact 是字段级，LiDAR/tactile/audio 是接口级；
8. `capability=0`，全部 mechanism-only。

### 12.5 执行后产物索引

| 产物 | 路径 |
|---|---|
| 收口报告 | `docs/experiments/PSS-W2-Closure.md` |
| P2 v2 正式报告 | `docs/experiments/PSS-P2-v2-Report.md` |
| 补检测 | `reports/experiments/p2_detected/` |
| 噪声档 | `reports/experiments/p2_tiers/` |
| 关系 | `reports/experiments/p2_relations/` |
| fault | `reports/experiments/p2_faults/` |
| P2 v2 | `reports/experiments/p2_v2/`、`bundles/p2_sim_v2/`、`bundles/p2_s4_v2/` |
| P3 适配层 | `pss/sensors/`、`contracts/sensor_manifests/` |
| P3 onboarding | `reports/experiments/p3_conformance/ONBOARDING_DEMO.md` |
| 冻结 | `reports/experiments/closure/FREEZE-W2.json`、`reports/experiments/p2_v2/FREEZE-p2v2.json` |
