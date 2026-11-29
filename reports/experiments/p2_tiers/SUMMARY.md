# P2-B1：噪声档结果

> 日期：2026-11-29
> 数据：`bundles/p2_tiers/{low,mid,high}`，`s1_occlusion_20` 3 seeds + `s1_camera_motion` 1
> 命令：`python -m pss.eval.scripts.run_gap_l2_memory --root bundles/p2_tiers --out reports/experiments/p2_tiers --variants full,no_memory,no_relations`

## 结果

| tier | full | no_memory | no_relations | full − no_memory |
|---|---:|---:|---:|---:|
| low | 1.000 | 0.636 | 1.000 | +0.364 |
| mid | 1.000 | 0.725 | 1.000 | +0.275 |
| high | 1.000 | 0.815 | 1.000 | +0.185 |

## Bar

| # | Bar | 实测 | 判定 |
|---|---|---|---|
| D1 | 每档 det rows > 0 | 254–1686 行 | ✅ |
| D2 | full 随噪声单调不升 | full 三档都是 1.000 | ✅（不变） |
| D3 | `full − no_memory` ≥ 0.10 至少两档 | 三档 +0.364 / +0.275 / +0.185 | ✅ |
| D4 | `no_relations` relations=0，身份不变 | relations 0，retention 1.000 | ✅ |

## 必须说明的两点

1. **full 完全不受这组噪声影响**：仍是 1.000。说明这套噪声（丢检测 + 位姿抖动 + 假阳性）没有打破 oracle 外观关联；不能据此声称“架构抗噪”。
2. **no_memory 随噪声升高反而变好**（0.636 → 0.725 → 0.815），不是单调变差；这更像噪声改变了关联路径，而不是“噪声让记忆更重要”。不能把它写成单调鲁棒性曲线。

## 未跑 no_entity 的原因

在噪声档上跑 `no_entity` 会为每帧每个检测（含假阳性）新建 track，`state.relations` 累计膨胀，`add_relation` 的 O(n) 去重导致运行时间爆炸（>5 分钟未完成）。已中止，改为 `full,no_memory,no_relations`；`no_entity` 在干净数据上已有结论（0.011–0.033）。

## 产物

- `reports/experiments/p2_tiers/REPORT.md`
- `reports/experiments/p2_tiers/metrics.json`
- `bundles/p2_tiers/`
