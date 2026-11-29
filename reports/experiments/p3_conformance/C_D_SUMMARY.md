# C（contact 注入 runtime）+ D（校准闸门）结果

> 日期：2026-11-30
> 范围：P3-4 contact 注入与事件指标；P3-7 校准闸门（A6）
> 数据：`bundles/dev/s1_occlusion_20/18c18c5e/seed0`

## C：contact 注入 runtime

### 新增

- `pss/sensors/adapters/contact.py`：
  - `contact_records(frames)`：`in_contact_with` / `grasped_by` → `RelationRecord`；
  - `ingest_contact(runtime, frames)`：按 step 写入 `runtime.relations.add_symbolic`；
  - `contact_event_count(frames)`。

### 结果

| 检查 | 结果 |
|---|---|
| 合成 bundle：`cube_00 in_contact_with table` | runtime 得到 1 条关系，字段正确 |
| `no_relations` variant | `ingest_contact` 写入 0 条，`state.relations == []` |
| 真实 bundle（`s1_occlusion_20` seed0） | adapter 帧数 24000，contact 对 24000 |
| GT `in_contact_with` 对数 | 24000，与 adapter 完全一致 |
| `grasped_by` | 该 bundle 为 0 行 |

**判定：字段级 + runtime 注入都通了；事件计数与 GT 完全一致。**

**边界**：adapter 读的是 `gt.parquet` 的 contact 注释，所以“24000 vs 24000”是同义反复，验证的是接线，不是独立接触感知。真实传感器需要另接 `force.wrench` / tactile。

## D：校准闸门（A6）

### 新增

- `pss/sensors/calibration.py`：
  - `CalibrationRecord`：`ref / modality / method / samples / ece / valid`；
  - `check_manifest(manifest, records, max_ece=0.10)` → `CalibrationReport`；
  - `CalibrationGate`：`allow(modality)` / `assert_allowed(modality)`。

### 规则

| 字段类型 | 规则 |
|---|---|
| `available: false` | `not_applicable`，不阻断 |
| sim / oracle 字段 | `allowed`，不要求校准（不阻断现有 sim 数据） |
| `provenance: real` 或 `fidelity: real-anchor` | **必须有 `calibration_ref` + 有效记录** |
| 缺 `calibration_ref` / 无记录 / `valid: false` / ECE > 0.10 | `rejected` |

### 结果

| 检查 | 结果 |
|---|---|
| 原生 sim manifest | rejected = ∅；`vision.rgb` allowed；`tactile` not_applicable |
| real 字段无 `calibration_ref` | rejected |
| real 字段有 ref 但无记录 | rejected |
| real 字段 + 有效记录（ECE 0.05） | allowed |
| real 字段 + ECE 0.25 | rejected |
| `assert_allowed` 未校准 | 抛 `CalibrationError` |

**判定：A6 的强制校准闸门在“真机字段”上成立；sim/oracle 字段不误伤。**

## 测试

```text
pytest tests/test_contact_runtime.py tests/test_calibration_gate.py \
       tests/test_contact_adapter.py tests/test_adapter_consistency.py \
       tests/test_proprio_adapter.py tests/test_sensor_manifest.py \
       tests/test_sensor_registry.py tests/test_vision_adapter.py
26 passed
```

## 产物

- `pss/sensors/adapters/contact.py`（注入函数）
- `pss/sensors/calibration.py`
- `tests/test_contact_runtime.py`
- `tests/test_calibration_gate.py`
