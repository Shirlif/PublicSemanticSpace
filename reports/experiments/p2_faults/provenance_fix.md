# Provenance 修复

> 日期：2026-11-30
> 问题：旧 s4 bundle 的 `pss_commit` 指向的 commit 不包含生成它的 `run_s4.py` / `skills.py`，导致“同 commit 不可复现”

## 改动

`pss/isaac/runner.py` 新增 `_source_provenance()`：

- `pss_commit`：git HEAD；
- `pss_dirty`：工作区是否 dirty；
- `pss_dirty_key_files`：关键文件在 `git status` 里的条目；
- `source_sha256`：以下文件的 sha256：
  - `scripts/run_s4.py`
  - `pss/isaac/runner.py`
  - `pss/isaac/skills.py`
  - `pss/isaac/faults.py`
  - `pss/isaac/bundle.py`
  - `pss/isaac/scene_builder.py`

使用位置：

- `pss/isaac/runner.py` 的 `stack`；
- `scripts/run_s4.py` 的 `stack`。

## 验证

重新生成 `_external/s4_provenance_check/.../grasp_slip/seed0`：

| 字段 | 值 |
|---|---|
| `pss_commit` | `440d6a2…` |
| `pss_dirty` | **true** |
| `pss_dirty_key_files` | `pss/isaac/bundle.py`、`pss/isaac/runner.py`、`scripts/run_s4.py` |
| `source_sha256` keys | 6 个关键文件齐全 |
| `skills.py` sha256 | `44b92790…` |
| outcome | task_success=true, faults=1 |

测试：`tests/test_provenance.py` 通过；`tests/test_bundle.py` 也通过。

## 边界

- **旧 bundle 不会 retroactively 获得新字段**；`bundles/dev` 和 `bundles/p2_s4_fixed` 都是修复前生成的，manifest 里只有 `pss_commit`。
- 要让新基线带 provenance，需要用当前代码重跑对应数据。
- `pss_dirty=true` 是正常的：当前工作区有本次改动；关键是 `source_sha256` 能精确标识代码。
