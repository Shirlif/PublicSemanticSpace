# S4-PSS 9 变体消融（dev，2026-11-30）

> 平台：RTX 4070 Laptop 8 GB，Isaac Sim 5.1，`device_class=dev`
> 任务：`specs/s4_pss_pick_place.yaml`（G1 base_fixed，PSS 选 cup/bin，规划 pick/place）
> 感知：Isaac GT 框/位姿 + class（oracle sensor，不用 GT id）
> 成功：GT cup 落入 bin 足迹且所有技能 `ok`
> 结果文件：`scorecards/S4_pss_ablation.{json,md}`；单条：`scorecards/s4_pss_ablation/<variant>_seed<k>.json`

## 结果

| variant | n | success | 95% CI (Wilson) | delta vs full | delta 95% CI | steps |
|---|---|---|---|---|---|---|
| full | 3 | 1.000 | [0.438, 1.000] | - | - | 284 |
| no_entity | 3 | 1.000 | [0.438, 1.000] | +0.000 | [+0.000, +0.000] | 284 |
| no_relations | 3 | 0.000 | [0.000, 0.562] | -1.000 | [-1.000, -1.000] | 244 |
| no_memory | 3 | 1.000 | [0.438, 1.000] | +0.000 | [+0.000, +0.000] | 284 |
| no_active_set | 3 | 1.000 | [0.438, 1.000] | +0.000 | [+0.000, +0.000] | 284 |
| no_uncertainty | 3 | 1.000 | [0.438, 1.000] | +0.000 | [+0.000, +0.000] | 284 |
| no_audit | 3 | 1.000 | [0.438, 1.000] | +0.000 | [+0.000, +0.000] | 284 |
| flat_context | 3 | 0.000 | [0.000, 0.562] | -1.000 | [-1.000, -1.000] | 244 |
| no_tools | 3 | 1.000 | [0.438, 1.000] | +0.000 | [+0.000, +0.000] | 284 |

- spec hash：`sha256:ff57707c68bd731ee77801d067fca334ca48b9b75ca2c262df7539669de838cc`
- bundles：`bundles/dev/s4_pss_pick_place/ff57707c/<variant>/seed<k>/`
- delta 用按 seed 配对的 bootstrap（5000 次）；n=3 的 CI 很宽，只作 dev 方向性判断。

## 解读

1. **只有 `no_relations` / `flat_context` 掉到 0。** 这两个变体的 `NullRelationLayer`
   让 `assert_fact(cup, on, table)` 变成 no-op，规划器拿不到 `pick` 的前置条件，
   计划为空。这说明 S4 的规划路径确实依赖事实存储层，不是脚本硬编码。
2. **`no_entity` / `no_memory` / `no_active_set` / `no_uncertainty` / `no_audit` / `no_tools`
   在 basic pick-place 上与 full 无差异。** 这是合理的：basic 任务没有遮挡、没有改位、
   没有置信度冲突、没有回滚、没有工具调用，这些层没有被压力测试到。
   不能据此说“这些层无用”；它们的信号在 S1/S6 的遮挡/改位/回滚场景里。
3. **`no_tools` 与 full 相同**，因为当前 S4 执行层不走工具调用路径。

## 局限

- dev 3 seeds、oracle 传感器、单一简单任务；不是 official 的 9 变体 × 50 episodes × 3 seeds。
- 关系选择任务（`s4_pss_relation.yaml`）和记忆任务（`s4_pss_memory.yaml`）不在本表；
  它们已有 5-seed 单变体结果，关系/记忆消融需要单独跑。
- 结论只能外推到“S4 basic 的规划依赖事实层”；不能外推到“其余层在 S4 无用”。
