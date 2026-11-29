# PSS 传感器接入清单（P3-8）

> 日期：2026-11-30
> 目的：把“新平台接入 PSS”变成 manifest + adapter + 1 个 bundle 的固定流程
> 原则：manifest 只描述平台有什么；adapter 只做搬运；缺模态标 `unavailable`

---

## 0. 目标

一个新平台（仿真器、机器人、数据集）接入 PSS，只需要：

1. 一份 `SensorManifest`（描述字段）；
2. 一个 `SensorAdapter`（读 bundle → `SensorFrame`）；
3. 一个能跑通的 bundle；
4. 通过一致性检查。

**不需要改 `pss/runtime/`、`pss/contracts/` 的语义。**

---

## 1. 写 manifest

放到 `contracts/sensor_manifests/<platform>.yaml`。

必填：`source` / `platform` / `robot` / `version` / `fields`。  
每个 field：

| 字段 | 说明 |
|---|---|
| `modality` | `vision.rgb` / `vision.depth` / `proprio.joint` / `contact` / `tactile` / `lidar.pointcloud` … |
| `native_key` | 平台里的原生字段；不可用时可为 null |
| `shape` / `dtype` / `unit` / `frame` / `rate_hz` | 描述性，不强制 |
| `calibration_ref` | 真机字段必填；sim/oracle 可 null |
| `provenance` | `sim` / `real` / `derived` / `oracle` / `unknown` |
| `fidelity` | `sim-high` / `sim-mid` / `real-anchor` / `unavailable` |
| `available` | 平台默认是否提供 |

**不要**为了“满足 PSS”而把没有的模态写成 available。

校验：

```python
from pss.sensors import load_manifest
m = load_manifest("contracts/sensor_manifests/<platform>.yaml")
m.validate()
```

---

## 2. 写 adapter

放到 `pss/sensors/adapters/<modality>.py`：

```python
class MyAdapter:
    name = "my_platform.vision"
    manifest = load_manifest(...)

    def read(self, bundle):
        for row in ...:
            yield SensorFrame(step=..., t_s=..., modality="vision.rgb",
                              payload={...}, provenance="sim")
```

规则：

- 不修改 bundle；
- 缺的模态直接不 yield，不要伪造；
- 真机字段必须带 `calibration_ref`；
- vision/entity 路径优先用 `replay_with_adapters` 做一致性。

---

## 3. 注册（自动过校准闸门）

```python
from pss.sensors import CalibrationRecord
from pss.sensors.registry import register_adapter

register_adapter(
    MyAdapter.name,
    MyAdapter,
    calibration_records=[CalibrationRecord(ref="cal1", modality="force.wrench")],
)
```

- sim/oracle 字段：不需要校准，直接通过；
- real / real-anchor 字段：缺 `calibration_ref`、缺记录、记录无效、ECE > 0.10 → `CalibrationError`；
- 重复注册需要 `replace=True`。

---

## 4. 跑一致性

```bash
python -m pss.eval.scripts.run_adapter_conformance \
  --bundle bundles/dev/s1_occlusion_20/18c18c5e/seed0 \
  --adapter all \
  --out reports/experiments/p3_conformance
```

判定：

| 检查 | Bar |
|---|---|
| manifest 校准闸门 | 无 rejected |
| frames | > 0 |
| 不可用模态被 emit | 不允许 |
| vision/entity 路径 | native vs adapter `id_retention` 差 ≤ 0.01 |
| 非 vision 路径 | 字段级检查；不要求 retention |

`run_conformance` 返回的 `ConformanceResult` 里包含 `passed`、`metric_diff`、`notes`。

---

## 5. 加测试

至少两条：

1. manifest 能 load/validate；
2. adapter 能读一个 bundle，字段正确；
3. 如果是 vision 路径，native vs adapter retention 差 ≤ 0.01；
4. 如果是 real 字段，未校准注册必须抛 `CalibrationError`。

参考：
- `tests/test_sensor_manifest.py`
- `tests/test_vision_adapter.py`
- `tests/test_adapter_consistency.py`
- `tests/test_calibration_gate.py`
- `tests/test_adapter_conformance.py`

---

## 6. 验收清单

- [ ] manifest 在 `contracts/sensor_manifests/`，`validate()` 通过
- [ ] adapter 在 `pss/sensors/adapters/`，`read()` 能产出 `SensorFrame`
- [ ] `register_adapter` 通过（sim 或已校准 real）
- [ ] `run_adapter_conformance` 的 `passed=True`
- [ ] vision 路径 `metric_diff ≤ 0.01`
- [ ] 缺模态标 `unavailable`，不抛异常、不伪造
- [ ] 有测试覆盖 manifest、adapter、注册闸门
- [ ] 不改 PSS 核心
