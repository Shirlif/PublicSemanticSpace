# L2 baseline D1 结果

> 日期：2026-11-29
> commit：`440d6a2`；Python 3.13.7
> 命令：`python -m pss.eval.scripts.run_gap_l2_memory --root bundles/dev --out reports/experiments/l2_baseline`
> 产物：`reports/experiments/l2_baseline/{metrics.json,REPORT.md,zero_signal_audit.md}`

---

## 1. 预注册 bar 判定

| # | Bar | 预期 | 实测 | 判定 |
|---|---|---|---|---|
| B1 | valid bundle 数 | 19 | **19 / 33** | ✅ |
| B2 | 复现 `l2_memory_all` 的 valid 聚合 | 1.000 / 0.827 / 0.270 | **1.000 / 0.827 / 0.270** | ✅（差 0.000） |
| B3 | 方向性 | full > no_memory > no_entity | **1.000 > 0.827 > 0.270** | ✅ |
| B4 | 消融生效 | no_entity switches > full | **47.47 > 0.00** | ✅ |
| B5 | 关系接线 | s3 上 full `relations_n ≥ 1`，no_relations = 0 | **170 vs 0** | ✅ |
| B6 | 关系层不改变身份 | s3 上 full 与 no_relations retention 差 ≤ 0.02 | **1.000 vs 1.000，差 0.000** | ✅ |
| B7 | detector 不是主杠杆 | camera oracle vs real 的 full retention 差 ≤ 0.05 | **1.000 vs 1.000，差 0.000** | ✅ |
| H6 | 零信号可解释 | 14 个零信号 group 都有原因 | **14/14 的 `obs_detections` 为 0 行** | ✅ |

**D1 通过。** 没有触发停止规则。

---

## 2. 实体指标

### 2.1 Valid bundles（19/33）

| variant | n | ID retention | switches | reappearance | facts mean | relations mean | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| full | 19 | **1.000** | 0.00 | 1.000 | 0.00 | 137.92 | 1.891 |
| no_memory | 19 | **0.827** | 0.56 | — | 0.00 | 277.22 | 3.489 |
| no_entity | 19 | **0.270** | 47.47 | — | 0.00 | 4617.96 | 52.775 |
| no_relations | 19 | 1.000 | 0.00 | 1.000 | 0.00 | 0.00 | 0.936 |

### 2.2 Overall（33，含零信号）

| variant | n | ID retention | switches |
|---|---:|---:|---:|
| full | 33 | 0.576 | 0.00 |
| no_memory | 33 | 0.476 | 0.32 |
| no_entity | 33 | 0.156 | 27.33 |
| no_relations | 33 | 0.576 | 0.00 |

Overall 低于 valid，是因为 14 个零信号 episode 的 full retention 为 0；这是预期，不是新发现。

---

## 3. 关系层

`s3_relations_ood/66399bd6/seed0`：

| variant | ID retention | switches | relations mean |
|---|---:|---:|---:|
| full | 1.000 | 0.00 | **170.00** |
| no_memory | 1.000 | 0.00 | 170.00 |
| no_entity | 0.020 | 49.00 | 3551.00 |
| no_relations | 1.000 | 0.00 | **0.00** |

- `no_relations` 保持身份 1.000，但关系读数归零：relation-layer 对照成立。
- `no_entity` 的 3551 是累积关系对 + 每帧新 ID 的预期膨胀，不做结论。

---

## 4. 零信号审计

14/14 零信号 episode 的 `obs_detections.parquet` 为 **0 行**：

- `s1_occlusion` 0 行；同 spec 的 `s1_occlusion_oracle` 372 行 / 4 ids；
- `s1_camera_motion` 0 行；同 spec 的 `s1_camera_oracle` 301 行 / 4 ids；
- `g1_load` 0 行（装配冒烟）；
- `s4_g1_pick_place` 11 个 fault 全是 0 行，GT 2 个 id。

详细表见 `reports/experiments/l2_baseline/zero_signal_audit.md`。

结论：不是 replay/runtime bug，是这些 bundle 没写检测流；valid 规则正确；s4 只做 task/events 诊断。

---

## 5. 回归测试

```text
python -m pytest tests/test_relation_replay.py tests/test_deadline_guard.py tests/test_gt_firewall.py -q
12 passed
```

---

## 6. D2 待做

1. 分组拆解：`s1_occlusion_20`（5 seeds）、`s6_memory`（5 eps）、`s3_relations_ood`、`s4` task/events；
2. 对 19 个 valid bundle 做 bundle-level bootstrap 95% CI；
3. 导出 `baseline.csv`（一行一个 `bundle × variant`）；
4. 把结果写进 `docs/experiments/PSS-L2-Baseline-Report.md`。
