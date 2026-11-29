# P3 外部平台 onboarding demo

> 日期：2026-11-30
> 平台：`demo_platform`（mock 外部格式，字段名与 PSS 不同）
> 数据：`_external/demo_platform_bundle/`（由 `s1_occlusion_20/seed0` 转换）

## 外部格式

| 文件 | 列 |
|---|---|
| `platform_frames.parquet` | `frame_id, time_s, rgb_path, depth_path, cam_pose, joint_q, ee_pose` |
| `platform_detections.parquet` | `frame_id, time_s, object_ref, bbox, confidence, category, position, orientation, embedding` |

PSS 字段名（`step/t_s/image_ref/emb_ref/pose_xyz/...`）没有出现在外部文件里；映射由 adapter 做。

## 新增

| 文件 | 作用 |
|---|---|
| `contracts/sensor_manifests/demo_platform.yaml` | 描述性 manifest |
| `pss/sensors/adapters/demo_platform.py` | `DemoPlatformVisionAdapter`，字段映射 |
| `scripts/make_demo_platform_bundle.py` | 把 PSS bundle 转成 external 格式（保留 PSS 参考文件） |
| `tests/test_demo_platform_onboarding.py` | 端到端 onboarding 测试 |

## 结果

```bash
python scripts/make_demo_platform_bundle.py \
  --source bundles/p2_sim_v2/dev/s1_occlusion_20/18c18c5e/seed0 \
  --out _external/demo_platform_bundle --force

python -m pss.eval.scripts.run_adapter_conformance \
  --bundle _external/demo_platform_bundle --adapter demo
```

| 项 | 值 |
|---|---|
| passed | **true** |
| frames | 200 |
| metric | id_retention |
| native | 1.000 |
| adapter | 1.000 |
| diff | **0.000** |
| unavailable emitted | none |
| manifest rejected | none |

## 接入清单对照

- [x] manifest 在 `contracts/sensor_manifests/`，validate 通过
- [x] adapter 在 `pss/sensors/adapters/`，read 产出 `SensorFrame`
- [x] 外部字段名与 PSS 不同，adapter 负责映射
- [x] `run_adapter_conformance` passed
- [x] vision 路径 diff ≤ 0.01（0.000）
- [x] 有测试覆盖

## 边界

- 这是 **mock 外部平台**，不是真实传感器；
- 数据由 PSS bundle 转换而来，验证的是 **adapter 映射与一致性链路**，不是外部数据的真实有效性；
- 真实平台接入时，manifest 的 `calibration_ref` 和 `source_sha256` 必须填实。
