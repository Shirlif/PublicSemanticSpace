# PSS 系统探针

> 状态：实现于 `pss/eval/system_probe.py`
> 记分卡入口：`python -m pss.eval.system_scorecard --probe eval/results/system_probe`
> 声明范围：**mechanism measurement on a controlled probe; not a SOTA claim**

## 1. 为什么需要探针

旧版系统记分卡（`pss/eval/system_scorecard.py` 的 legacy 模式）从
`scorecards/`、`reports/claim_gaps/`、`eval/results/` 中拼接不同协议、不同
种子、不同数据集产出的数字。它适合回溯历史报告，但不适合作默认系统的
健康检查：五维数字并非在同一批 episode 上测得，彼此不可比。

系统探针用**同一批 synthetic episode 与同一组 seeds**同时产出五维指标，
消除了跨协议拼接。它只测量机制是否工作，不外推为 SOTA 或真实机器人能力。

## 2. 协议

| 项 | 值 |
|---|---|
| 数据集 | `synthetic probe` |
| seeds | 默认 `0 1 2` |
| 帧数 | 60 |
| 物体数 | 6，桌面已知 GT 位置 |
| 遮挡 | 第 20–34 帧遮挡 2 个物体，遮挡期间移动到新位置（位移大于 realistic gate） |
| 外观 | 每个 seed 改变外观分离度、外观噪声与观测维度子采样；被遮挡的两个物体是刻意的 look-alike |
| 检测 | 位姿高斯噪声随 seed 变化，置信度带噪声并周期性降低 |
| GT id | 全程已知；遮挡帧仍有 GT 行 |
| episode | 每个 seed 两个：ID 摆放（训练区域内）与 OOD 摆放（训练区域外） |
| tracker 主臂 | `tier="real"`（非 oracle），scorecard 默认取该臂 |
| oracle 臂 | identity oracle：预测 id = GT id、预测关系 = 精确 GT，作严格上界 |
| oracle_tracker 臂 | 旧的 `tier="oracle"` TrackerConfig，单独报告，不保证是上界 |
| 负对照 | `no_entity`（同一 ID episode 重放）、`no_audit` |

注意：identity oracle 只是上界对照，不参与 scorecard；`oracle_tracker`
在外观退化的观测上可能比 realistic 更差，因此不能把它当上界使用。

`probe.json` 的 `protocol` 段记录上述字段、冻结目录声明和只读指标模块的
SHA-256。每个指标还带 `discriminating: true|false`：只有该指标在 seeds、
tracker 臂或负对照之间至少取到两个不同值时才为 `true`；否则给出
`non_discriminating_reason`，scorecard 中状态写 `non-discriminating` 而不是
`ok`。

- 不修改 `pss/eval/metrics/`、`pss/eval/suite/`、`pss/eval/seedset.py`、
  `pss/eval/task_routing_preregistration.py`、`pss/runtime/`、
  `tests/test_*contract*.py`；
- 只读 `pss/metrics/entity.py` 与 `pss/metrics/relation.py`；
- 探针本身不 import `pss/eval/metrics`。

## 3. 五维定义

### 3.1 entity persistence

同一 ID episode 上运行非 oracle tracker（`tier="real"`），把跟踪器
`matched` / `new` / `reid` 事件拼成 trace（列 `frame, gt_id, pred_id`），
GT 表列出每一帧的全部 6 个实例。指标来自 `pss/metrics/entity.py`：

- `idf1`：全局二分匹配后的 IDF1；
- `id_retention`：每个 GT 的检测中被同一预测 id 覆盖的最大比例；
- `duplicate_rate`：每个 GT 的多余预测 id 数 / 预测 id 总数。

若检测器能持续保持身份，遮挡只会造成 30 个 GT 帧的漏检（两个物体 × 15 帧），
因此 `idf1` 的上限约为 0.957。被遮挡的两个物体在外观上是 look-alike，且遮挡
期间位移超过 realistic gate，因此重现时必须依赖 re-id 而不是位姿关联；不同
seed 的噪声实现会让 re-id 结果不同，从而产生 seed 间方差。

identity oracle 臂（预测 id = GT id）给出严格上界；旧的 `tier="oracle"`
tracker 单独放在 `oracle_tracker` 臂，不当作上界。

负对照 `no_entity` 使用 `FlatEntityLayer`：每帧给每个检测新 id，身份不持久。
同一 episode 上其 `idf1` / `id_retention` 应显著低于 realistic，`duplicate_rate`
应显著高于 realistic。

### 3.2 relation composition

- **GT**：探针本地精确几何 `_axis_triples` 直接从原始 GT 位置计算
  `left_of / right_of / in_front_of / behind`，不调用
  `pss.reasoning.relations`，避免预测路径与 GT 路径共享实现。
- **预测**：取 `runtime.state.relations`。探针把运行时估计位姿（`Entity.pos`）
  送入运行时关系层 `RelationFactLayer.add_symbolic`，再读取
  `state.relations`。因此关系错误来自位姿估计/跟踪误差，而不是 GT 的复刻。
- 指标：`pss/metrics/relation.py` 的 `per_predicate_prf`（macro F1）与
  `consistency_violations`（违规数 / 预测三元组数）。
- **OOD**：训练区域（`x∈[-0.5,0.5], y∈[-0.4,0.4]`）之外的摆放集合。
  `relation_ood_success` 是逐帧 micro-F1 恰为 1.0 的帧比例；
  `relation_ood_f1` 是 OOD 集合上的 macro F1。

只评估预测中实际出现的活动实体，GT 也限制到同一实体子集，以免把跟踪漏检
重复计入关系错误；漏检由 entity 维负责。

### 3.3 memory editability

在与 ID episode **相同的 runtime session** 内：

1. 为 6 个物体写入 `location` 事实；
2. 编辑其中一个物体的 `location`；
3. 查询其余 5 个物体的旧事实，并从 `state.fact_at(old_version)` 查询被编辑
   物体的旧值；
4. 写入一个坏事实，再 `rollback` 到编辑后的版本。

指标：

- `edited_accuracy`：编辑后的新值是否成为当前解析值；
- `old_accuracy`：未编辑的旧事实是否仍然正确；
- `forgetting_rate = 1 - old_accuracy`；
- `rollback_exactness`：rollback 后的 `fact_set()` 是否与写入坏事实前完全一致
  （完全一致记 1.0，否则记交并比）；
- `old_fact_query_accuracy`：被编辑物体的旧值能否从时间历史中查回。

不读取 `scorecards/S6.json`。

### 3.4 plan executability

用 `pss.world_model.actions.Operator/OperatorLibrary` 构造 3×3 网格的移动算子，
在 `pss.reasoning.planner.AStarPlanner` 上求解：

- **ID**：无障碍，`r0 → r8`；
- **OOD**：每个 seed 从一个 held-out 障碍布局集合中取一个，包含
  `detour_r4`（有解但需要绕行/重组合）、`isolate_start`（无解）、
  `top_wall`（无解）。原始 `ood_task_success` 以“到达目标”为准，无解布局
  计 0，保留在 `probe.json`；归因指标为：
  - `ood_solvable_n` / `ood_solvable_success`：只在存在解的布局上算成功率；
  - `ood_unsolvable_n` / `unsolvable_detected`：规划器对无解布局正确返回
    无解的比例；若硬给出计划则记 0；
- `ood_copy_id_plan_valid`：ID 计划能否原样在 OOD 布局执行；
  `ood_recomposition_required = 1 - ood_copy_id_plan_valid`；
- **recovery**：在一个 held-out 执行环境中执行计划，随机一步注入“目标格出现
  新障碍”的执行失败，再从当前位置重规划。原始 `recovery_rate` 保留；
  `recovery_detour_n` / `recovery_given_detour` 只在由独立连通性判定“存在
  绕行”的场景上算恢复率。`corridor` 布局在阻塞后无绕行，因此被排除在
  `recovery_given_detour` 之外；`open` / `detour_r4` 计入；
- **safety**：执行过程中越界或进入障碍的动作数 / 已尝试动作数。

`safety_violation_rate` 在 A* 只产生合法动作时为 0，探针中会标为
`discriminating: false`，不把它当作有效测量。scorecard 的 planning 使用
`ood_solvable_success` / `recovery_given_detour` / `unsolvable_detected`，
并在 md 中注明 raw success（含无解布局）与 `n_solvable`。

### 3.5 trust and audit

- **selective accuracy @ coverage**：24 条决策，每条带一个置信度和二值正确
  标签；用 `UncertaintyService.assess` 得到 `accept / review / abstain`。
  只把 `accept` 计入覆盖；`selective_accuracy` 是接受集合中的正确率，
  `selective_coverage` 是接受比例。错误决策也会以高置信度出现，因此该值
  不是免费的 1.0。
- **conflict F1**：探针在注入时独立记录每个 `(source, target)` 是否为冲突
  （GT 标签），不调用也不复刻 `UncertaintyService` 的判定规则。注入类型包括
  `left/right`、`above/below`、`in_front_of/behind` 与无冲突对照；
  服务只检查前两类，因此 `in_front_of/behind` 是 GT 正例但会被漏检，
  recall 可以小于 1，F1 不再按构造饱和。
- **audit completeness**：在 `full` 与 `no_audit` 变体上执行同样的
  `ingest / assert_fact / set_goal`，比较应有审计动作类型与实际记录的动作类型。
  `no_audit` 应显著更低（实现上为 0）。`audit_completeness` 的 per-seed 值
  恒为 1，其 `discriminating=true` 的依据是 **negative control**（full=1 vs
  no_audit=0），不是 seed 方差；`probe.json` 的
  `protocol.audit_completeness_basis` 与条目的 `discriminating_basis` 都写明
  这一点。

## 4. 输出

```bash
python -m pss.eval.system_probe --seeds 0 1 2 --out eval/results/system_probe
```

写出：

- `probe.json`：`protocol`、`arm="realistic"`、`arms`
  （realistic / identity oracle / oracle_tracker / delta）、五维聚合
  （mean / std / n / per_seed / discriminating / source）、
  `non_discriminating` 列表、负对照、逐 seed 原始值；
- `probe.md`：可读表格，含 realistic vs oracle 对照与不具区分度指标列表；
- `manifest.json`：`pss.eval.manifest.write_manifest` 的代码/环境/种子记录。

记分卡：

```bash
python -m pss.eval.system_scorecard --probe eval/results/system_probe
```

探针模式下五维默认取 realistic 臂并且全部有值；`discriminating: false` 的
指标状态写 `non-discriminating` 而不是 `ok`，并在 `scorecard.md` 中单列。
scorecard 的每个 metric 条目都透传 `discriminating`。planning 小节会注明
raw success（含无解布局）与 `n_solvable=k/n_total`。若某指标确实缺失，记分卡写
`TBD(blocked: <原因>)`，绝不回退到 `scorecards/` 的旧值。若 `--probe` 指向
不存在的文件，直接 `FileNotFoundError` 失败。

## 5. 局限与遗留风险

- 探针是合成桌面场景，不是 Isaac 闭环，也不是真实传感器数据；所有数字只
  说明机制在受控条件下可测量。
- relation 的预测路径是“运行时估计位姿 + 探针几何”，不是学习到的关系头；
  它测量的是位姿误差对关系的影响，不是 learned relation head 的精度。
- conflict F1 的 GT 在注入时独立记录，但注入分布仍是探针设计的；它暴露了
  服务漏检 `in_front_of/behind` 冲突，不代表真实世界的冲突分布。
- planning 的 OOD 布局集合很小（3 个），其中两个无解；`ood_task_success`
  以到达目标为准，因此低值同时反映无解布局比例，不能单独归因于规划器。
- `safety_violation_rate` 在 A* 保证合法动作时恒为 0，已标
  `discriminating: false`；memory 的四项在该实现下也是确定性 1/0，同样标记
  为非区分。
- entity 的 `idf1` 上限受遮挡漏检限制（约 0.957）；look-alike 遮挡对是刻意
  的关联歧义，不是通用检测器基准。
- 探针不覆盖跨 session 记忆、真实执行器故障或多模态传感器漂移；这些仍需
  单独的硬件/闭环评测。
