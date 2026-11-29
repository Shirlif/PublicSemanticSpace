# P3 适配层一致性（D）与 contact adapter（C）

> 日期：2026-11-30
> 范围：P3-2 vision/entity 路径一致性；P3-4 contact adapter 字段级验证
> 数据：`bundles/dev/s1_occlusion_20/18c18c5e/seed0`

## P3-2：adapter vs native

| 路径 | trace rows | ID retention |
|---|---:|---:|
| native `replay_bundle(full)` | 1764 | **1.000** |
| adapter `replay_with_adapters(full)` | 1764 | **1.000** |
| 差值 | 0 | **0.000** |

**判定：通过。** 验收 bar 是 ≤0.01，实测 0.000；两条路径生成的 entity trace 行数也完全一致。

- adapter 路径：`BundleVisionAdapter` → `vision.detections` frames → `Observation` → `build_runtime("full")` → `entity_trace`；
- native 路径：`pss.detect.replay.replay_bundle`；
- 两条路径使用相同的 `Observation` 字段、one-hot/embedding fallback 和 runtime 构造。

## P3-4：contact adapter

| 项 | 结果 |
|---|---|
| 文件 | `pss/sensors/adapters/contact.py` |
| 输入 | `gt.parquet` 的 `contact_points` / `net_force_n` / `in_contact_with` / `grasped_by` |
| 输出 | `SensorFrame(modality="contact", payload={...})`，每个对象每个 physics step 一帧 |
| 测试 | 2 行合成 GT：2 帧，字段 `instance_id` / `net_force_n` 正确 |
| manifest | `contact` 标 `available: true` |

**边界**：contact adapter 目前是**字段级**读取，还没有注入 runtime 的 facts/relations，因此“contact 事件指标与 native 一致”尚未测；它不是本次 D 的 entity retention 一致性范围。

## 测试

```text
pytest tests/test_contact_adapter.py tests/test_adapter_consistency.py \
       tests/test_proprio_adapter.py tests/test_sensor_manifest.py \
       tests/test_sensor_registry.py tests/test_vision_adapter.py
19 passed
```

## 产物

- `pss/sensors/consistency.py`
- `pss/sensors/adapters/contact.py`
- `tests/test_adapter_consistency.py`
- `tests/test_contact_adapter.py`
- `contracts/sensor_manifests/pss_native_isaac.yaml`（contact 可用）
