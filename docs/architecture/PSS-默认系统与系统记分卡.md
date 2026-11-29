# PSS 默认系统与系统记分卡

本文对应 P0-L2：定义 **PSS 默认系统**（哪些组件在默认路径里、哪些刻意排除），
并给出 **五维架构体检记分卡** 的口径、来源与运行方式。

- 代码：`pss/system.py`、`pss/eval/system_scorecard.py`
- 指标定义：`docs/architecture/PSS-架构评测指标.md` §9
- 产物：`eval/results/system_scorecard/{scorecard.json,scorecard.md,manifest.json}`

## 1. 默认系统

默认系统由 `pss.system.build_default_runtime(**overrides)` 构建。它直接转调
`pss.runtime.PSSRuntime`，**不复制任何层实现**；无参构造即当前默认：

| 组件 | 默认行为 |
|---|---|
| `EntityLayer` | 持久 slot、ID、属性、置信度、provenance；学习到的 relation head 与 active-set policy（checkpoint 缺失时按 `PSS_ALLOW_FALLBACK=1` 回退） |
| `RelationFactLayer` | 类型化关系、版本化事实、冲突/推导、学习到的 write gate（同样受 fallback 环境变量控制） |
| `UncertaintyService` | 冲突标记与弃权 |
| `RuntimePlanner` | goal → plan |
| `OutputRouter` | action / language / safety 路由 |
| `CognitiveState` | 版本化状态，默认开启审计 |

默认选项见 `pss.system.DEFAULT_RUNTIME_OPTIONS`：`audit=True`、
`uncertainty_enabled=True`、`use_default_relations/active/write=True`、
`permissions="admin"`。

`overrides` 原样传给 `PSSRuntime`，用于单点实验，例如
`build_default_runtime(audit=False)`；未知参数由构造函数抛 `TypeError`。

`pss.system.describe_default()` 返回 `version`（读 `pss.__version__`）、
`components`、`default_options` 与 `extensions`（含每个排除项的一行理由）。

## 2. 默认路径之外

`pss.system.DEFAULT_EXTENSIONS` 明确列出**不在**默认路径里的模块，理由见
`pss.system.EXTENSION_REASONS`：

| 扩展 | 为什么不在默认路径 |
|---|---|
| `contact_event` | `pss.events` 是 opt-in 的 C1–C5 接触事件层；默认 runtime 不 import，且依赖接触事件数据 |
| `task_routing_authority_gate` | `pss.routing.gate` 是 opt-in；R4b 比较发现普通 vote 的 OOD 迁移更好，默认融合仍是 uniform vote |
| `scene_3d` | `pss.scene` 是 S1 三维场景模型/benchmark，与 runtime 默认使用的 1D 关系规则分离 |
| `boundary_prior` | `pss.reasoning.relations` 中的 Bayes/KDE 边界校准器是 boundary benchmark 的诊断上限，不是运行时组件 |

把这些模块接入默认路径属于架构变更，不能靠一次 import 完成。

## 3. 系统记分卡

`pss.eval.system_scorecard` 按 §9 的五个架构体检维度输出指标。每个条目固定为：

```json
{"name": "...", "value": 0.0, "unit": "fraction", "source": "scorecards/....json", "status": "ok"}
```

约束：

- **只读**已有产物：`scorecards/`、`reports/claim_gaps/`、`eval/results/`；
- 每个非空值必须带 `source` 路径；
- 仓库里找不到的指标写 `value: null`，`status: "TBD(blocked: <具体原因>)"`，
  **禁止**填占位数字；
- 输入文件按内容哈希写入同目录 `manifest.json`。

### 3.1 维度与来源

| 维度 | 指标 | 当前来源 |
|---|---|---|
| entity | IDF1 / ID retention / duplicate rate | `scorecards/S2_real.json` |
| memory | edited / old / forgetting / rollback exactness | `scorecards/S6.json` |
| relation | relation F1 / consistency violation rate | `scorecards/s3_relations_ood_relations.json` |
| relation | relation OOD success | `eval/results/relation_coverage/coverage.json`（P5b，满区域覆盖 5/5） |
| planning | OOD task success | `eval/results/pss_vs_transformer/p5b_closed_loop.json`（PSS arm） |
| planning | recovery / safety violation | **TBD**（见下） |
| trust | selective accuracy / coverage | `eval/results/boundary_bench/boundary_bench.json`（3 seeds 均值） |
| trust | conflict F1 | **TBD** |
| trust | audit completeness | `eval/results/upper_bound/u5_fixed/audit_completeness.json` |

`old_accuracy` 对应 S6 的 `old_forgetting` 字段（旧事实仍正确的比例）；
`consistency_violation_rate` 取 `episodes[0].pred_consistency_rate`
（违规数 / 关系三元组数）。

### 3.2 当前 TBD

| 指标 | 阻塞原因 | 现有可复现输入 |
|---|---|---|
| `planning.recovery_rate` | `scorecards/S5.json` 明确是 `scripted_baseline=True`、`note="scripted policy with suction proxy; not PSS recovery"`，不能当作默认运行时恢复率 | `python scripts/score_s4_s5.py --out scorecards`（只能复现脚本基线） |
| `planning.safety_violation_rate` | 仓库中没有 `safety_violation` 字段；P5b 的 `invalid` 是非法动作率，不是安全违规 | `python -m pss.eval.scripts.run_version_b_composition --out eval/results/version_b`（产出 invalid-action） |
| `trust.conflict_f1` | `scorecards/S7.json` 把 `conflict_f1` 固定为 `null`，并注明需要 PSS uncertainty trace | `python -m pss.eval.scripts.run_runtime`（生成 `conflict_flagged` trace；F1 聚合仍需补） |

补上这些指标时必须把新产物写入上面扫描的目录，并在 `system_scorecard.py`
中增加对应字段读取；不要直接改常量或填数字。

### 3.3 口径提醒

- entity 来自单个 dev episode（frozen-real detector），只能当 smoke 估计；
- memory 来自 dev S6 session 且用 oracle detections，`edited_samples` 很小；
- relation F1/consistency 来自 `s3_relations_ood` 单 episode；
- planning OOD success 是 P5b closed-loop 的 PSS arm（5 seeds），不是默认
  runtime 经故障注入 harness 的结果；
- trust 的 selective accuracy/coverage 来自 CLEVR boundary benchmark（3 seeds）。

## 4. 运行

```bash
python -m pss.eval.system_scorecard --out eval/results/system_scorecard
# 或
make system-scorecard
```

测试：

```bash
python -m pytest tests/test_system_scorecard.py -q
```

`make system-scorecard` 只读产物，不改变 `ci-fast` 的现有行为。
