# P2 基线 v2（带 provenance）

> 日期：2026-11-30
> 目的：用新 provenance 代码重跑 s4 11 faults + P2-C 数据；验证结果与 v1 一致
> 数据：`bundles/p2_s4_v2/`、`bundles/p2_sim_v2/`
> 命令：`run_gap_l2_memory` / `run_relation_eval`

## Provenance 覆盖

| 项 | 结果 |
|---|---|
| v2 bundles | **31**（11 s4 + 10 s1 + 5 s6 + 5 s3） |
| 缺 `source_sha256` / `pss_dirty` 的 manifest | **0** |
| 每个 manifest 的关键文件 sha256 | 6 个齐全 |
| `pss_dirty` | true（当前工作区含修复代码） |

## 结果对比（v2 vs v1）

| 数据 | 指标 | v1 | v2 |
|---|---|---|---|
| `s1_occlusion_20` 10 seeds | full / no_memory / no_relations | 1.000 / 0.602 / 1.000 | **1.000 / 0.602 / 1.000** |
| `s6_memory_occlusion_lhs` 5 seeds | full / no_memory / no_relations | 1.000 / 0.873 / 1.000 | **1.000 / 0.873 / 1.000** |
| `s3_relations_ood_lhs` 5 seeds | full / no_memory / no_relations | 1.000 / 1.000 / 1.000 | **1.000 / 1.000 / 1.000** |
| s3 关系 F1 | 5 seeds | 1.000 | **1.000**（TP 8100–8700） |
| s4 11 faults | full / no_memory / no_entity / no_relations | 1.000 / 1.000 / 0.065 / 1.000 | **1.000 / 1.000 / 0.065 / 1.000** |

## s4 task success（v2）

- 9/11 `true`；
- `object_remove` = false（预期）；
- `occlusion_insert` = false（与 v1 fixed matrix 一致；旧 true 不可复现，见 `reports/experiments/p2_faults/occlusion_insert_audit.md`）。

## Caveat（不变）

1. 检测是 oracle/GT boxes，不是真实感知；
2. 关系 F1=1.0 仍是同义反复；
3. 记忆效应只在 3/5 个 LHS 布局出现；
4. s4 短 episode 的 `no_memory` 1.000 不代表记忆无效；
5. `capability=0`，mechanism-only。

## 产物

- `bundles/p2_s4_v2/`、`bundles/p2_sim_v2/`
- `reports/experiments/p2_v2/{s1_occlusion_20,s6_memory_occlusion_lhs,s3_relations_ood_lhs,s4_faults,relations}/`
- `reports/experiments/p2_v2/FREEZE-p2v2.json`

## 结论

**v2 与 v1 在全部指标上一致，且每个 manifest 都带 provenance。**  
从这以后，P2 基线以 v2 为准。
