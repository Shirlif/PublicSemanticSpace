# W2 A–E 汇总

> 日期：2026-11-30
> A：P2-C2 记忆压力 spec；B：P2-C3 s3 多 seed；C：P3-5/6 多模态接口；D：`grasp_slip` 审计；E：conformance 进 CI

## A：P2-C2 `s6_memory_occlusion`

- 新 spec：`specs/s6_memory_occlusion.yaml`（5 个 sub-episode + 3 次 `occlusion_insert`）
- 5 个 seed，30 obs，82 det，3 ids
- 结果：full **1.000** / no_memory **0.894** / no_relations 1.000
- `full − no_memory = 0.106`，刚好过 F2 的 0.10 门槛

**Caveat（必须写）**：`seed_policy.pose_sampling: fixed`，5 个 seed 的布局完全一样，per-seed 都是 0.894。  
所以这是“一个确定性布局上的 0.106”，不是 5 个独立 seed 的统计证据。要变成真正的 seed 证据，需要把 `pose_sampling` 改成 `latin_hypercube` 后重跑。

## B：P2-C3 `s3_relations_ood` 5 seeds

- 5 个 seed，50 obs，500 det，10 ids
- full / no_memory / no_relations 都是 **1.000**；relations 170 / 170 / 0
- 关系 F1：5 个 seed 全部 **1.000**（TP 6932 / FP 0 / FN 0）

**Caveat**：`s3_relations_ood` 也是 `pose_sampling: fixed`，5 个 seed 布局相同；F1=1.0 仍是 oracle 几何的同义反复。  
“5 seeds”目前只证明 pipeline 可重复，不证明跨布局泛化。

## C：P3-5/6 多模态接口

新增：

- `contracts/sensor_manifests/generic_multimodal.yaml`
- `pss/sensors/adapters/lidar.py`
- `pss/sensors/adapters/tactile.py`
- `pss/sensors/adapters/audio.py`
- `tests/test_multimodal_adapters.py`

行为：
- 有 `lidar.parquet` / `tactile.parquet` / `audio_meta.parquet` 时产出 `SensorFrame`；
- 缺失时返回空，不抛异常；
- manifest 标 `available: true`（接口级），但不代表真实数据已有。

## D：`grasp_slip` 事件审计

根因：`scripts/run_s4.py` 注入了两次：

1. 通用 `if args.fault:` 注入一次；
2. `if args.fault == "grasp_slip" and attempt == 0:` 再注入一次。

manifest 的 `faults_injected=1 if args.fault else 0` 是硬编码，所以事件 2 条、计数 1。  
详见 `reports/experiments/p2_faults/grasp_slip_audit.md`。

## E：conformance 进 CI

- `Makefile` 新增 `adapter-conformance` target；
- `.github/workflows/ci.yml` 新增 `Adapter conformance` step（`make adapter-conformance`）；
- 本地 `make` 不可用（Git Bash 无 make），已用等价 pytest 命令验证：
  **32 passed**。

## 测试

```text
pytest tests/test_adapter_conformance.py tests/test_calibration_gate.py \
       tests/test_contact_adapter.py tests/test_contact_runtime.py \
       tests/test_multimodal_adapters.py tests/test_proprio_adapter.py \
       tests/test_sensor_manifest.py tests/test_sensor_registry.py \
       tests/test_vision_adapter.py
32 passed
```

## 下一步

1. A/B 的 `pose_sampling` 改 `latin_hypercube` 后重跑，拿真正的 seed 方差；
2. B 加新 predicate（如 `near`）再做 OOD；
3. C 接真实点云/触觉/音频数据后再做一致性；
4. D 修 `run_s4.py` 的重复注入 + 计数；
5. E 在 CI 里跑通。
