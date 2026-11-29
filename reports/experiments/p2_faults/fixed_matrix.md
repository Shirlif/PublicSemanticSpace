# S4 修复后 11-fault 矩阵

> 日期：2026-11-30
> 数据：`bundles/p2_s4_fixed/s4_g1_pick_place/fbfcc066/<fault>/seed0`

| fault | task success | faults_injected (manifest) | fault events | full | no_memory | no_entity |
|---|---|---:|---:|---:|---:|---:|
| `base_disturb` | True | 1 | 1 | 1.000 | 1.000 | 0.077 |
| `camera_dropout` | True | 1 | 1 | 1.000 | 1.000 | 0.077 |
| `grasp_slip` | True | 1 | 1 | 1.000 | 1.000 | 0.077 |
| `joint_limit` | True | 1 | 1 | 1.000 | 1.000 | 0.077 |
| `lighting_shock` | True | 1 | 1 | 1.000 | 1.000 | 0.077 |
| `none` | True | 0 | 0 | 1.000 | 1.000 | 0.077 |
| `object_relocate` | True | 1 | 1 | 1.000 | 1.000 | 0.038 |
| `object_remove` | False | 1 | 1 | 1.000 | 1.000 | 0.016 |
| `occlusion_insert` | False | 1 | 1 | 1.000 | 1.000 | 0.067 |
| `path_blocked` | True | 1 | 1 | 1.000 | 1.000 | 0.077 |
| `twin_swap` | True | 1 | 1 | 1.000 | 1.000 | 0.056 |

## 判定

- 事件/计数：11/11 一致；`grasp_slip` 从 2 条事件 → **1 条**，manifest 也是 1；`none` 是 0/0。
- 身份指标：full 1.000、no_memory 1.000、no_entity 0.065，与旧矩阵一致。
- **task success 有一处变化**：`occlusion_insert` 从旧 bundle 的 true 变成 false；连续两次重跑都是 false（steps 169），不是随机抖动。
- `object_remove` 仍是 false（预期）。
- 因此 D 只验证了“事件/计数修复”；`occlusion_insert` 的成功率变化需要单独审计，不能写成“修复后任务结果不变”。

## 产物

- `bundles/p2_s4_fixed/...`（11 faults + oracle 检测）
- `reports/experiments/p2_faults/fixed_replay/{REPORT.md,metrics.json}`
- 本文件
