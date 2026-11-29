# P2-B3：关系正确性结果

> 日期：2026-11-29
> 数据：`bundles/dev/s3_relations_ood/66399bd6/seed0`
> 命令：`python -m pss.eval.scripts.run_relation_eval --root bundles/dev/s3_relations_ood --out reports/experiments/p2_relations`

## 结果

| 项 | 值 |
|---|---:|
| TP | 6932 |
| FP | 0 |
| FN | 0 |
| micro precision | 1.000 |
| micro recall | 1.000 |
| micro F1 | **1.000** |
| macro F1（support ≥ 20） | **1.000** |

按 predicate：

| predicate | support | precision | recall | F1 | low support |
|---|---:|---:|---:|---:|---|
| left_of | 1850 | 1.000 | 1.000 | 1.000 | False |
| right_of | 1850 | 1.000 | 1.000 | 1.000 | False |
| in_front_of | 1600 | 1.000 | 1.000 | 1.000 | False |
| behind | 1600 | 1.000 | 1.000 | 1.000 | False |
| above | 16 | 1.000 | 1.000 | 1.000 | **True** |
| below | 16 | 1.000 | 1.000 | 1.000 | **True** |

## 怎么读

- `pred_relations` 用的是 track id；脚本用 `entity_trace` 在同一 step 映射到 GT id；
- step 按仿真时间对齐（检测 10 Hz → GT 120 Hz，最近时间点）；
- 这批检测是 oracle、关系由同一几何算出，**F1=1.000 接近同义反复**；它验证的是“对齐/映射/打分代码正确”，不是“关系泛化能力”；
- `above` / `below` 的 support=16 < 20，按 E4 标 `low_support`，不进 macro F1。

## Bar

| # | Bar | 实测 | 判定 |
|---|---|---|---|
| E1 | s3 macro F1 ≥ 0.90 | 1.000 | ✅（oracle，注意同义反复） |
| E2 | `no_relations` 的 runtime `relations_n = 0` | 已有 B5：170 → 0 | ✅ |
| E3 | OOD predicate 单独报告 | 已按 predicate 拆分 | ✅ |
| E4 | support < 20 标 `low_support` | above/below 16 → `low_support` | ✅ |

## E2 的修正

`pred_relations.parquet` 是**几何关系计算**，独立于 runtime 的 `no_relations` 变体；即使 `no_relations`，`pred_relations` 仍然非空。  
所以 `no_relations` 的对照应看 `pss_trace.relations_n`（已从 170 → 0），而不是 `pred_relations` 的 F1。

## 下一步

要在“有意义的关系泛化”上测 F1，需要：
1. 对 `bundles/p2_tiers/*` 用 `replay_bundle(write=True, variant="full")` 重新生成 `pred_relations`（当前 tier 只跑了 `write=False`）；
2. 再跑 `run_relation_eval`，看噪声/丢检测下的 F1；
3. 或在 P2-C 新数据上做 relation OOD。
