# `occlusion_insert` task_success 变化审计

> 日期：2026-11-30
> 问题：旧 bundle `task_success=true`，修复后重跑两次都是 `false`

## 证据

| 项 | 旧 bundle | 新 bundle |
|---|---|---|
| 路径 | `bundles/dev/s4_g1_pick_place/fbfcc066/occlusion_insert/seed0` | `bundles/p2_s4_fixed/.../occlusion_insert/seed0` |
| spec hash | `fbfcc066…` | `fbfcc066…`（相同） |
| `pss_commit` | `0d9f40b` | `440d6a2` |
| task_success | **true** | **false** |
| steps | 151 | 169 |
| place step | 91 | 109 |
| cup 最终 | `[0.098, -0.087, 0.850]` | `[0.061, -0.181, 0.790]` |
| place status | ok | ok |

新 bundle 连续重跑两次，都是 false、steps 169——**确定性行为，不是随机抖动**。

## 关键发现：旧 bundle 的 `pss_commit` 无法复现

旧 manifest 记录 `pss_commit=0d9f40b`，但该 commit **不包含**生成它所需的文件：

```text
$ git cat-file -e 0d9f40b:scripts/run_s4.py
fatal: path 'scripts/run_s4.py' exists on disk, but not in '0d9f40b'

$ git cat-file -e 0d9f40b:pss/isaac/skills.py
fatal: path 'pss/isaac/skills.py' exists on disk, but not in '0d9f40b'
```

`scripts/run_s4.py` 和 `pss/isaac/skills.py` 是在之后的 `ae50c23` / `b7b7b5b` 才进入 git 的。  
也就是说：**旧 bundle 是用“工作区里未提交的 runner/skills”生成的，manifest 的 commit 只是当时 HEAD，不是实际代码。**

## 结论

- `occlusion_insert` 的 success 变化**不是本次 `grasp_slip` 事件修复造成的**；那条路径（通用注入）对 `occlusion_insert` 没有改。
- 变化来自**旧 runner/skills 与当前提交版本的漂移**：旧 bundle 的 success 不可从 manifest 复现，不能当基线。
- 当前代码下 `occlusion_insert` 是确定性 false（两次 169 steps）；这是目前可复现的结果。
- 旧的“10/11 success”矩阵因此不能直接引用；应以 `bundles/p2_s4_fixed`（当前 HEAD 生成）为准。

## 建议

1. **基线切换**：s4 fault 矩阵以 `bundles/p2_s4_fixed` 为 v1；旧 `bundles/dev/s4_*` 标 `legacy-unreproducible`。
2. **修复 provenance**：manifest 的 `pss_commit` 应同时记录：
   - `git HEAD`；
   - 工作区是否 dirty；
   - 关键文件（`run_s4.py`、`skills.py`、`faults.py`）的 sha256；
   否则“同 commit 不可复现”会再次发生。
3. **如果希望 `occlusion_insert` 成功**：需要单独审计 occluder board 与 place 路径的碰撞；当前数据不能支持“修复后任务结果不变”的说法。

## 产物

- 本文件
- 旧/新 bundle 路径见上表
- 新矩阵：`reports/experiments/p2_faults/fixed_matrix.md`
