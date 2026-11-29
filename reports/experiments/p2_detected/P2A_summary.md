# P2-A：检测补全结果

> 日期：2026-11-29
> 命令：`python -m pss.eval.scripts.run_gap_l2_memory --root bundles/p2_detected --out reports/experiments/p2_detected`

## 一句话

14 个零信号 bundle 全部补上 oracle 检测；14/14 变为 valid；与原 19 个 valid 合并为 **33/33**。

## Bar

| # | Bar | 实测 | 判定 |
|---|---|---|---|
| C1 | 14 个副本 det rows > 0 | 10–372 行 | ✅ |
| C2 | valid ≥ 28/33 | 14/14；合并 33/33 | ✅ |
| C3 | s1_occlusion / s1_camera_motion full > 0.5 | 1.000 / 1.000 | ✅ |
| C4 | 与 `_oracle` 兄弟差 ≤ 0.05 | s1_occlusion 1.000/0.608/0.011 vs `_oracle` 1.000/0.608/0.011；camera 1.000/0.546/0.014 vs 1.000/0.546/0.014 | ✅ |
| C5 | s4 每个 fault full > 0.5 | 全部 1.000 | ✅ |
| C6 | task_success 不变 | 11/11 与原始 manifest 一致 | ✅ |

## 结果（14 个补检测 bundle）

| variant | retention | switches |
|---|---:|---:|
| full | 1.000 | 0.00 |
| no_memory | 0.940 | 0.14 |
| no_entity | 0.061 | 25.80 |
| no_relations | 1.000 | 0.00 |

## 合并（33 个 valid）

| variant | 原 19 | 新 14 | 合并 33 |
|---|---:|---:|---:|
| full | 1.000 | 1.000 | 1.000 |
| no_memory | 0.827 | 0.940 | 0.875 |
| no_entity | 0.270 | 0.061 | 0.181 |
| no_relations | 1.000 | 1.000 | 1.000 |

## 注意

- 补的是 **oracle 检测**，不是真实感知；机制级结论不变。
- s4 的 11 个 fault 是短 episode，`no_memory` 全 1.000 不代表记忆无效，只代表这些片段没有漏帧压力。
- `bundles/dev` 未被修改；新数据在 `bundles/p2_detected/`。
