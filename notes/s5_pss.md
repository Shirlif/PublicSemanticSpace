# S5-PSS 故障恢复（dev，2026-11-30）

> 平台：RTX 4070 Laptop 8 GB，Isaac Sim 5.1，`device_class=dev`
> 任务：`specs/s4_pss_pick_place.yaml`（G1 `base_fixed`，PSS 在环选目标、规划、执行）
> 感知：Isaac GT 框/位姿 + class（oracle sensor，不用 GT id）
> 注入：`pss/isaac/faults.py` 的 10 类故障；每类 3 seeds
> 判定：`recovery = 注入后仍达成目标 / 注入次数`；按类分报，不报平均数
> 结果：`scorecards/S5_pss.{json,md}`；单条：`scorecards/s5_pss/<fault>_full_seed<k>.json`

## 结果（main variant = full，base_fixed）

| fault | n | recovery | 95% CI (Wilson) | attempts |
|---|---|---|---|---|
| occlusion_insert | 3 | 1.000 | [0.438, 1.000] | 1.0 |
| object_relocate | 3 | 1.000 | [0.438, 1.000] | 1.0 |
| object_remove | 3 | 0.000 | [0.000, 0.562] | 3.0 |
| grasp_slip | 3 | 1.000 | [0.438, 1.000] | 2.0 |
| camera_dropout | 3 | 1.000 | [0.438, 1.000] | 1.0 |
| lighting_shock | 3 | 1.000 | [0.438, 1.000] | 1.0 |
| twin_swap | 3 | 1.000 | [0.438, 1.000] | 1.0 |
| joint_limit | 3 | 0.667 | [0.208, 0.939] | 2.3 |
| base_disturb | 3 | 1.000 | [0.438, 1.000] | 1.0 |
| path_blocked | 3 | 1.000 | [0.438, 1.000] | 1.0 |

- spec hash：`sha256:ff57707c68bd731ee77801d067fca334ca48b9b75ca2c262df7539669de838cc`
- bundles：`bundles/dev/s4_pss_pick_place/ff57707c/full/<fault>/seed<k>/`
- 这是 **PSS 在环**的 recovery，不是 `scorecards/S5.md` 的脚本基线。

## 解读

1. **可恢复类**：遮挡、改位、抓滑、相机掉线、光照突变、孪生替换、基座扰动、路径阻塞
   都在 1–2 次尝试内恢复。`object_relocate` / `occlusion_insert` 的 1.0 说明 PSS
   在故障后重新观测、更新事实、重新规划是有效的。
2. **`grasp_slip` 需要 2 次尝试**：第一次 grasp 后被注入滑脱，`place` 因物体不再被携带
   而失败；第二次重新观测、重新抓取、放置成功。这是设计上期望的 recovery 路径。
3. **`object_remove` 为 0 是构造性的**：目标物体被移出工作区，目标不可达；
   按 `recovery = 仍达成目标` 的定义应为 0。该故障的相关指标是
   `reappearance` / `provenance`（S1/S6），不是 recovery。
4. **`joint_limit` 2/3**：seed1 三次尝试均失败（reach 超时），是技能层在极限关节位姿下
   的恢复失败，不是 PSS 选错目标；其余两个 seed 在第二次尝试恢复。
5. **`base_disturb` / `path_blocked` 在 `base_fixed` 上只记事件**（ADR-001），
   物理注入需要轮式附表；本表 1.0 表示事件注入不破坏任务，不是物理扰动下的恢复能力。

## 必须说明的 bug 修复

`FaultInjector.grasp_slip` 原来用 asset id（`cup_01`）去查 `SkillExecutor.carried`，
但 `carried` 的键是 USD prim path（`/World/Assets/cup_01`），所以滑脱注入是 no-op。
2026-11-30 已修复为同时接受 asset id 与 prim path；本表是修复后的结果。
`scorecards/S5.md`（脚本基线）的 `grasp_slip` 行是修复前的 no-op，不得引用。

## 局限

- dev 3 seeds、oracle 传感器、吸盘代理；不是 official 的 3 seeds × 20 episodes/类。
- 技能层仍是吸盘代理 + 单段 IK；`joint_limit` 的失败归因在技能层，不在 PSS。
- 只跑 `full`；预注册的 3 个关键变体（`no_entity` / `no_memory` / `no_uncertainty`）
  在 official 上跑，dev 未跑。
