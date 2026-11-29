# PSS W1/W2 收口报告

> 日期：2026-11-30
> 范围：`docs/plans/PSS-P2-P3-任务计划.md` 的 W1/W2
> 状态：计划内任务全部有产物；未完成项作为 deferred 明确列出
> 结论：**W1/W2 收口；不新增 claim，`capability=0` 不变**

---

## 0. 一句话

**初始 W1/W2 的 13 项任务都已完成并有产物；后续的“没完没了”来自审计连锁，不是任务没做完。现在冻结当前状态，进入 P2 基线 v2 和 P3 外部平台 onboarding。**

---

## 1. 状态矩阵

### W1

| 任务 | 状态 | 产物 | 关键结论 / caveat |
|---|---|---|---|
| P2-A 检测补全 | ✅ | `bundles/p2_detected/`、`reports/experiments/p2_detected/` | 14/14 补检测；与原 19 合并 33/33 valid |
| P2-B1 噪声档 | ✅ | `bundles/p2_tiers/`、`reports/experiments/p2_tiers/` | bar 全过；full 三档都是 1.000，不能声称抗噪 |
| P2-B3 关系正确性 | ✅ | `pss/eval/scripts/run_relation_eval.py`、`reports/experiments/p2_relations/` | s3 F1=1.000；oracle 几何同义反复 |
| P2-B4 fault 矩阵 | ✅ | `reports/experiments/p2_faults/` | 11 faults；`grasp_slip` 双注入已修；`occlusion_insert` success 变化已审计 |
| P3-0 SensorManifest | ✅ | `pss/sensors/manifest.py`、4 份 catalog | 描述性 manifest，不强制平台改造 |
| P3-1 Adapter registry | ✅ | `pss/sensors/registry.py` | 注册时自动过校准闸门 |
| P3-2 RGB-D 一致性 | ✅ | `pss/sensors/consistency.py`、`tests/test_adapter_consistency.py` | native vs adapter retention 差 **0.000** |

### W2

| 任务 | 状态 | 产物 | 关键结论 / caveat |
|---|---|---|---|
| P2-C0 Isaac preflight | ✅ | `_external/p2_sim_preflight/` | 原生 Isaac 5.1 可用；`sim run` 不写检测，必须补 `pss detect` |
| P2-C1 10 seeds | ✅ | `bundles/p2_sim/dev/s1_occlusion_20/` | full 1.000 / no_memory 0.602，完全复现 |
| P2-C2 记忆压力 spec | ✅ | `specs/s6_memory_occlusion{,_lhs}.yaml`、`bundles/p2_sim/` | fixed 0.106；LHS 0.127，但只有 3/5 布局有效 |
| P2-C3 s3 5 seeds | ✅ | `specs/s3_relations_ood_lhs.yaml`、`bundles/p2_sim/` | 5 布局 F1=1.000；仍是 oracle 同义反复 |
| P3-3 proprio adapter | ✅ | `pss/sensors/adapters/proprio.py` | q/qd/tau + ee_pose；IMU 标不可用 |
| P3-4 contact adapter | ✅ | `pss/sensors/adapters/contact.py` | 字段级 + runtime 注入；24000 vs 24000 |
| P3-5/6 LiDAR/tactile/audio | ✅ | `pss/sensors/adapters/{lidar,tactile,audio}.py` | 接口级；无真实数据 |
| P3-7 校准闸门 | ✅ | `pss/sensors/calibration.py` | real 字段缺校准 → `CalibrationError` |
| P3-8 conformance + CI | ✅ | `pss/sensors/conformance.py`、`Makefile`、`.github/workflows/ci.yml` | 32 个传感器/适配层测试通过 |

### 额外工作（计划外，但已闭环）

- relation 读数接线修复 + 回归测试；
- D1–D3 baseline、bootstrap CI、FREEZE；
- fixed seed → LHS 重跑；
- `grasp_slip` 双注入修复；
- `occlusion_insert` success 审计；
- provenance 修复（`pss_dirty` + `source_sha256`）；
- CI `adapter-conformance` target。

---

## 2. 必须保留的 caveat

1. **oracle 检测**：P2-A/P2-C 的检测是 GT boxes 或 oracle，不是真实感知。
2. **关系 F1 是同义反复**：`pred_relations` 与 GT 由同一几何算出，F1=1.0 不证明泛化。
3. **记忆效应不均匀**：`s6_memory_occlusion_lhs` 只有 3/5 布局有 0.212 差距；2/5 布局检测从未缺失。
4. **短 episode 不验证记忆**：s4 的 `no_memory` 全 1.000，是 13–49 帧没有漏帧压力。
5. **旧 s4 bundle 不可复现**：`pss_commit=0d9f40b` 不包含 `run_s4.py` / `skills.py`；旧 success 不能当基线。
6. **`occlusion_insert` 当前 false**：连续两次 169 steps；旧 true 不可复现。
7. **P3 适配层程度不一**：vision 有 0.000 一致性；proprio/contact 字段级；LiDAR/tactile/audio 仅接口。
8. **没有真实传感器 / sim2real / G2 相机**：G2 全感官仍被 Vulkan 平台限制卡住。

---

## 3. Deferred（明确不在本轮继续）

| 项 | 原因 |
|---|---|
| 用新 provenance 重跑全部 P2-C / s4 数据 | 代码已修，数据未重跑（B 项） |
| `occlusion_insert` success 根因/修复 | 只审计到“旧 bundle 不可复现” |
| 真实 LiDAR/tactile/audio 数据 | 只有接口，无数据源 |
| 新 predicate OOD | 未做 |
| `no_entity` 在 20 对象上的 O(n²) | 未优化，已在噪声/10-seed 实验中跳过 |
| G2 全感官 | 需要 Linux/云 GPU |

---

## 4. 冻结

- 机器可读：`reports/experiments/closure/FREEZE-W2.json`
- 人读：`reports/experiments/closure/FREEZE-W2.md`
- 冻结记录：git HEAD、工作区 dirty、关键产物 sha256、代码文件 sha256。

---

## 5. 下一步（按顺序）

1. **B：P2 基线 v2**——用新 provenance 代码重跑 s4 11 faults + P2-C 数据；
2. **C：P3 外部平台 onboarding**——一个外部格式的 manifest + adapter + 1 个 bundle + conformance。

**停止规则**：在 B/C 完成前，不开新的实验方向；不修改已冻结的 `bundles/dev`。

---

## 6. Claim 边界

- 本收口不新增 `notes/claims.json` 条目；
- `capability=0` 不变；
- 所有结果仍是 **mechanism-only**；
- 不能声称：真实感知、sim2real、G2 多相机、架构优于竞争基线。
