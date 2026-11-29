# P2-C1：`s1_occlusion_20` 扩到 10 seeds

> 日期：2026-11-30
> 生成：原生 Isaac 5.1（`D:\isaac\env`）+ `pss detect --tier oracle`
> 数据：`bundles/p2_sim/dev/s1_occlusion_20/18c18c5e/seed0..9`
> 命令：`run_gap_l2_memory --root bundles/p2_sim/dev/s1_occlusion_20 --variants full,no_memory,no_relations`

## 数据

| 项 | 值 |
|---|---|
| seeds | 10（0–9） |
| 每 seed obs | 100 |
| 每 seed 检测 | 1734–1787 行 |
| 身份数 | 20 |

## 结果

| variant | mean retention | 95% CI |
|---|---:|---|
| full | **1.000** | [1.000, 1.000] |
| no_memory | **0.602** | [0.600, 0.604] |
| no_relations | 1.000 | [1.000, 1.000] |

配对 `full − no_memory`：

| 项 | 值 |
|---|---:|
| per-seed 范围 | 0.393–0.404 |
| mean | **0.398** |
| 95% CI | **[0.396, 0.400]** |

## 与 5-seed baseline 对比

| 项 | 5 seeds（`bundles/dev`） | 10 seeds（`bundles/p2_sim`） |
|---|---:|---:|
| full | 1.000 | 1.000 |
| no_memory | 0.602 | **0.602** |
| full − no_memory | +0.398 | **+0.398** |

**结论：完全复现，seed 间非常稳（0.596–0.607）。**

## Bar

| # | Bar | 实测 | 判定 |
|---|---|---|---|
| F1 | `full − no_memory` ≥ 0.10，CI 不含 0 | +0.398，CI [0.396, 0.400] | ✅ |

## 未跑 no_entity 的原因

20 个对象 × 100 帧，`no_entity` 每帧新建 track，`state.relations` 累计膨胀，`add_relation` 的 O(n) 去重导致 >10 分钟未完成。已在 5-seed 干净数据上得到 `no_entity ≈ 0.011`；10-seed 的 no_entity 不是 F1 bar 的必需项。

## 产物

- `bundles/p2_sim/dev/s1_occlusion_20/18c18c5e/seed0..9`
- `reports/experiments/p2_sim/s1_occlusion_20/{REPORT.md,metrics.json,SUMMARY.md}`
