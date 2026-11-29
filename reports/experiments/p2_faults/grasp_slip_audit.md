# `grasp_slip` 事件审计

> 日期：2026-11-30
> bundle：`bundles/dev/s4_g1_pick_place/fbfcc066/grasp_slip/seed0`
> 现象：`events.parquet` 有 2 条 `fault_injected`，manifest 记 `faults_injected=1`

## 证据

事件表：

| t_s | kind | detail |
|---:|---|---|
| 0.375 | fault_injected | `{"kind":"grasp_slip","target":"cup_01"}` |
| 0.458 | fault_injected | `{"kind":"grasp_slip","target":"cup_01"}` |
| 1.225 | task_end | `{"success":true,...}` |

manifest：`counts.faults_injected = 1`，`outcome.task_success = true`。

## 根因

`scripts/run_s4.py` 注入了两次：

1. 通用入口（任何 `--fault`）：
   ```python
   if args.fault:
       detail = injector.inject(args.fault, _fault_params(args.fault, spec))
   ```
2. grasp 专用分支（仅 `grasp_slip`，且 `attempt == 0`）：
   ```python
   if args.fault == "grasp_slip" and attempt == 0:
       detail = injector.inject("grasp_slip", {"target": "cup_01"})
   ```

manifest 的 `faults_injected` 是硬编码：
```python
faults_injected=1 if args.fault else 0
```
所以它不随事件数变化。

## 判定

- 不是数据损坏，是 **driver 重复注入 + 计数硬编码**；
- `grasp_slip` 的 2 条事件是同一个 fault 的两次注入，不是两个不同 fault；
- 任务仍成功（脚本策略重试），所以 outcome 不受影响。

## 修复建议

1. 通用入口跳过 `grasp_slip`，只让 grasp 分支注入；或
2. 保留两次注入但在 `detail_json` 里标 `attempt`，并把 `faults_injected` 改成 `len(fault_events)`；
3. 推荐 **1 + 2**：一次注入、计数由实际事件派生，报告里不再手写 1。

## 影响范围

- 只影响 `s4_g1_pick_place` 的 fault 事件计数；
- `full/no_memory/no_entity` 的 retention 不受影响（补检测后仍是 1.000/1.000/0.077）；
- `score_s4_s5.py` 只读 `task_success`，不受影响。

## 修复（2026-11-30）

`scripts/run_s4.py` 已改：

1. 通用入口跳过 `grasp_slip`：
   ```python
   if args.fault and args.fault != "grasp_slip":
       ...
   ```
   只保留 grasp 分支的一次注入。
2. `faults_injected` 改为事件派生：
   ```python
   faults_injected=sum(1 for event in events if event.get("kind") == "fault_injected")
   ```

回归验证（重新生成 `_external/s4_fix_check/.../grasp_slip/seed0`）：

| 项 | 值 |
|---|---|
| `fault_injected` 事件 | **1** |
| manifest `faults_injected` | **1** |
| `task_success` | true |

原先 `bundles/dev/.../grasp_slip/seed0` 仍保留 2 条事件（历史数据），不覆盖；新跑的数据已一致。
