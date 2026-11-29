# P3-8：适配层一致性套件 + 接入清单结果

> 日期：2026-11-30
> 数据：`bundles/dev/s1_occlusion_20/18c18c5e/seed0`
> 命令：`python -m pss.eval.scripts.run_adapter_conformance --bundle ... --adapter all`

## 结果

| adapter | passed | frames | metric | diff | unavailable emitted |
|---|---:|---:|---|---:|---|
| `pss_native_isaac.vision` | ✅ | 200 | id_retention | **0.000** | none |
| `pss_native_isaac.proprio` | ✅ | 1200 | —（字段级） | — | none |
| `pss_native_isaac.contact` | ✅ | 24000 | —（字段级） | — | none |

- vision 路径：native vs adapter retention 都是 1.000，差 0.000；
- proprio：读 `robot_state` + `obs_frames`；
- contact：读 24000 行 GT contact 注释；
- 三个 adapter 都没有 emit manifest 标记为 unavailable 的模态。

## 新增

| 文件 | 作用 |
|---|---|
| `pss/sensors/conformance.py` | `run_conformance(bundle, adapter_cls)` → `ConformanceResult` |
| `pss/eval/scripts/run_adapter_conformance.py` | CLI，`--adapter all|vision|proprio|contact` |
| `docs/plans/PSS-传感器接入清单.md` | 新平台接入清单：manifest → adapter → 注册 → 一致性 → 测试 |
| `tests/test_adapter_conformance.py` | 5 个测试：三个 adapter + 校准注册拒绝/通过 |

## 校准闸门接入注册

`register_adapter` 现在会：

1. 要求 adapter 暴露 `SensorManifest`；
2. 跑 `check_manifest`；
3. 如果 real/real-anchor 字段缺 `calibration_ref`、缺记录、记录无效或 ECE > 0.10 → 抛 `CalibrationError`；
4. sim/oracle 字段不误伤。

测试：
- 未校准 real adapter → `CalibrationError`；
- 带有效 `CalibrationRecord` → 注册成功。

## 测试

```text
pytest tests/test_adapter_conformance.py tests/test_contact_runtime.py \
       tests/test_calibration_gate.py tests/test_contact_adapter.py \
       tests/test_adapter_consistency.py tests/test_proprio_adapter.py \
       tests/test_sensor_manifest.py tests/test_sensor_registry.py \
       tests/test_vision_adapter.py
31 passed
```

## 边界

- 非 vision adapter 目前只做字段级一致性；没有 retention 指标。
- `missing_available` 会在 notes 里列出“该 adapter 没 emit 的可用模态”，但不判失败——每个 adapter 负责自己的模态，不是全平台适配器。
- `contact` 读的是 GT 注释，不是独立接触感知。
