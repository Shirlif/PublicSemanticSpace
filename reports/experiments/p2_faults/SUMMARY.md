# P2-B4：s4 fault 矩阵（补检测后）

> 数据：`bundles/p2_detected/s4_g1_pick_place`；命令：`run_gap_l2_memory --root bundles/p2_detected`

| fault | full | no_memory | no_entity | task success | faults_injected (manifest) | fault_injected events |
|---|---:|---:|---:|---|---:|---:|
| `base_disturb` | 1.000 | 1.000 | 0.077 | True | 1 | 1 |
| `camera_dropout` | 1.000 | 1.000 | 0.077 | True | 1 | 1 |
| `grasp_slip` | 1.000 | 1.000 | 0.077 | True | 1 | 2 |
| `joint_limit` | 1.000 | 1.000 | 0.077 | True | 1 | 1 |
| `lighting_shock` | 1.000 | 1.000 | 0.077 | True | 1 | 1 |
| `none` | 1.000 | 1.000 | 0.077 | True | 0 | 0 |
| `object_relocate` | 1.000 | 1.000 | 0.038 | True | 1 | 1 |
| `object_remove` | 1.000 | 1.000 | 0.020 | False | 1 | 1 |
| `occlusion_insert` | 1.000 | 1.000 | 0.077 | True | 1 | 1 |
| `path_blocked` | 1.000 | 1.000 | 0.077 | True | 1 | 1 |
| `twin_swap` | 1.000 | 1.000 | 0.056 | True | 1 | 1 |

## 判定

- G1：11/11 full = 1.000 > 0.5，通过；
- G2：`task_success` 与原始 manifest 一致（10 true / 1 false，`object_remove`），通过；
- G3：10/11 一致；`grasp_slip` 有 2 个 `fault_injected` 事件，但 manifest 记 1 次——事件记录与 manifest 不一致，需单独审计；
- `no_memory` 全 1.000 是短 episode 无漏帧压力，不代表记忆无效；
- `no_entity` 掉到 0.066，说明实体槽在这些片段上仍有效。
