# L2 baseline D1：零信号 bundle 审计

> 日期：2026-11-29
> 命令：`python -m pss.eval.scripts.run_gap_l2_memory --root bundles/dev --out reports/experiments/l2_baseline`
> 规则：`full` 的 `id_retention > 0.5` 才算 valid；33 个 episode 中 19 个 valid、14 个零信号。

---

## 1. 结论

**14/14 零信号 episode 的 `obs_detections.parquet` 都是 0 行。** 这不是 replay/runtime 的 bug，是数据完整性：这些 bundle 没有写检测流，所以没有可消融的身份信号。

---

## 2. 明细

| bundle | det rows | det steps | emb_ref ids | gt ids | trace rows | 诊断 |
|---|---:|---:|---:|---:|---:|---|
| `s1_occlusion/16ea9f38/seed0` | 0 | 0 | 0 | 4 | 0 | 基础 run 未写检测；同 spec 的 `_oracle` 有 372 行 |
| `s1_occlusion_oracle/16ea9f38/seed0` | 372 | 100 | 4 | 4 | 372 | valid 对照 |
| `s1_camera_motion/b4bb5f0e/seed0` | 0 | 0 | 0 | 4 | 0 | 基础 run 未写检测；同 spec 的 `_oracle` 有 301 行 |
| `s1_camera_oracle/b4bb5f0e/seed0` | 301 | 95 | 4 | 4 | 301 | valid 对照 |
| `g1_load/76a1659b/seed0` | 0 | 0 | 0 | 1 | 0 | 装配冒烟，无检测 |
| `s4_g1_pick_place/*/seed0`（11 faults） | 0 | 0 | 0 | 2 | 0 | 短 episode，无检测流；只做 task/events |

`emb_nonnull` 在 valid 的 `_oracle` 上也是 0：这是 oracle one-hot fallback，不是数据缺失。

---

## 3. 具体解释

### 3.1 `s1_occlusion` vs `s1_occlusion_oracle`

同一 spec hash `16ea9f38`：
- `s1_occlusion`：`obs_detections.parquet` 0 行；
- `s1_occlusion_oracle`：372 行、100 个 step、4 个 `emb_ref`、372 行 `entity_trace`。

说明前者是早期 run，检测表没有写；后者是补齐检测后的版本。**不是 runtime 在 0 行输入上崩了，而是输入就是空的。**

### 3.2 `s1_camera_motion` vs `s1_camera_oracle`

同一 spec hash `b4bb5f0e`：
- `s1_camera_motion`：0 行；
- `s1_camera_oracle`：301 行、95 个 step、4 个 id。

同理，前者缺检测流。

### 3.3 `g1_load`

10 个 obs frame、120 个 GT frame、1 个 GT id；`obs_detections` 0 行。它是“G1 装配冒烟”bundle，不用于身份指标。

### 3.4 `s4_g1_pick_place`（11 faults）

每个 fault 变体都是 `obs_detections` 0 行、GT 2 个 id（cup/bin），episode 13–49 帧。它们记录的是任务执行、事件、动作，不是检测跟踪流。**可用于 task success / events 诊断，不能用于 `id_retention`。**

| fault | obs frames | det rows | task success |
|---|---:|---:|---|
| `none` | 13 | 0 | true |
| `base_disturb` | 13 | 0 | true |
| `camera_dropout` | 13 | 0 | true |
| `grasp_slip` | 13 | 0 | true |
| `joint_limit` | 13 | 0 | true |
| `lighting_shock` | 13 | 0 | true |
| `occlusion_insert` | 13 | 0 | true |
| `path_blocked` | 13 | 0 | true |
| `twin_swap` | 18 | 0 | true |
| `object_relocate` | 26 | 0 | true |
| `object_remove` | 49 | 0 | false |

---

## 4. 处理决定

1. **不修 replay / runtime**：零信号是输入为空，不是代码 bug。
2. **valid 规则保持**：`full retention > 0.5` 是预注册的，不因这次审计改动。
3. **身份指标只用 valid bundle**：`s1_occlusion_oracle` / `s1_camera_oracle` / `_real` / `_noisy` 等有检测流的版本。
4. **s4 只用 task/events**：报告里单列，不进入 retention 聚合。
5. **要补这些组的身份数据**：走 P2（原生 Isaac 重新生成带检测的 bundle），不在 P1 里伪造。

---

## 5. 复现

```bash
python - <<'PY'
import glob, os, pandas as pd
for b in sorted(glob.glob("bundles/dev/**/seed*", recursive=True)):
    if not os.path.isdir(b): continue
    det = pd.read_parquet(os.path.join(b, "obs_detections.parquet"))
    if len(det) == 0:
        print(b)
PY
```
