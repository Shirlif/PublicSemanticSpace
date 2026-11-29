# A/B LHS 重跑 + D 修复汇总

> 日期：2026-11-30
> 目的：把 `pose_sampling: fixed` 的“假多 seed”换成 `latin_hypercube`，并验证 `grasp_slip` 修复

## A：`s6_memory_occlusion_lhs`（5 seeds，LHS）

| seed | full | no_memory | full − no_memory |
|---|---:|---:|---:|
| seed0 | 1.000 | 0.788 | 0.212 |
| seed1 | 1.000 | 1.000 | 0.000 |
| seed2 | 1.000 | 1.000 | 0.000 |
| seed3 | 1.000 | 0.788 | 0.212 |
| seed4 | 1.000 | 0.788 | 0.212 |

- mean diff **0.127**
- bootstrap 95% CI **[0.042, 0.212]**（不含 0）
- F2 bar `full − no_memory ≥ 0.10`：**通过**
- **但 2/5 seeds 没有差距**（no_memory = 1.000）；这不是“所有布局都有效”，是“部分布局有效”。

### 与 fixed 版对比

| 版本 | full | no_memory | diff | seed 方差 |
|---|---:|---:|---:|---|
| fixed（`s6_memory_occlusion`） | 1.000 | 0.894 | 0.106 | 0（5 seeds 相同） |
| LHS（`s6_memory_occlusion_lhs`） | 1.000 | 0.873 | **0.127** | 有（0.788 / 1.000） |

LHS 版才是真正的 seed 证据，但效应只出现在 3/5 个布局。

## B：`s3_relations_ood_lhs`（5 seeds，LHS）

| seed | TP | FP | FN | F1 |
|---|---:|---:|---:|---:|
| seed0 | 8700 | 0 | 0 | 1.000 |
| seed1 | 8700 | 0 | 0 | 1.000 |
| seed2 | 8100 | 0 | 0 | 1.000 |
| seed3 | 8500 | 0 | 0 | 1.000 |
| seed4 | 8200 | 0 | 0 | 1.000 |

- 5 个布局的 TP 不同（8100–8700），说明 LHS 确实换了布局；
- F1 全部 1.000，仍是因为 oracle 几何与 GT 同源；
- **但它证明了关系对齐/映射在不同布局上可重复**，比 fixed 版多一层证据。

## D：`grasp_slip` 修复验证

重新生成 `_external/s4_fix_check/.../grasp_slip/seed0`：

| 项 | 值 |
|---|---|
| `fault_injected` 事件 | 1 |
| manifest `faults_injected` | 1 |
| `task_success` | true |

修复内容：
- 通用注入跳过 `grasp_slip`；
- `faults_injected` 从事件派生。

审计文档：`reports/experiments/p2_faults/grasp_slip_audit.md`。

## 产物

- `specs/s6_memory_occlusion_lhs.yaml`
- `specs/s3_relations_ood_lhs.yaml`
- `bundles/p2_sim/dev/s6_memory_occlusion_lhs/...`
- `bundles/p2_sim/dev/s3_relations_ood_lhs/...`
- `reports/experiments/p2_sim/s6_memory_occlusion_lhs/`
- `reports/experiments/p2_sim/s3_relations_ood_lhs/`
- `reports/experiments/p2_relations/s3_lhs_5seeds/`

## 结论

1. **A 的 LHS 版通过 F2，但效应不均匀**（3/5 布局有效）；不能写成“架构在所有布局上都有记忆收益”。
2. **B 的 LHS 版跨布局 F1=1.0**，但对齐正确性仍建立在 oracle 几何上，不能当泛化能力。
3. **D 修复已验证**：新数据 1 事件 / 1 计数；历史 bundle 保留。
