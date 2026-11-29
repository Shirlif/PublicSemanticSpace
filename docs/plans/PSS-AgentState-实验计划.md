# PSS-AgentState 实验计划（Demo A）

> 日期：2026-11-29
> 状态：预注册。脚本 harness 已用 `--decoder scripted` 验证；真实 decoder 结果在 `docs/experiments/PSS-AgentState-Report.md`
> 关联：`docs/architecture/PSS-价值与适用域.md` §6 Demo A
> 实现：`pss/eval/scripts/run_agent_state_bench.py`、`pss/eval/agent_state_preregistration.py`

---

## 0. 一句话

**验证一个窄问题：在带版本化事实与审计的结构化状态上，decoder-backed agent 能否通过工具完成 update / rollback / 写后审计，而 context-only agent 在这些任务上结构性失败。** 不测语言质量，不测 frontier LLM 能力，不声称能力级结论。

---

## 1. 假设

| # | 假设 | 判定 |
|---|---|---|
| H1 | `structured_tools` 在 30 查询上 ≥0.90 | 准确率 |
| H2 | `flat_llm`（完整 JSON、无工具）≤0.75 | 准确率 |
| H3 | `raw_llm`（无状态、无工具）≤0.50 | 准确率 |
| H4 | `structured_tools` 在 update+rollback 两类上 ≥0.80，`flat_llm` ≤0.20 | 分类准确率 |
| H5 | `structured_tools` 的 citation coverage ≥0.90 | `verify_citations` |
| H6 | `structured_tools` 的 guard 类 ≥0.80；被拒写入 100% 记录 | 分类准确率 + denial log |
| H7 | 若 `flat_llm` 在 update+rollback 上 ≥0.90，则 demo 无区分度 | 反向判据 |

---

## 2. 查询集

固定 30 条，6 类 × 5：

| 类别 | 内容 | 关键检查 |
|---|---|---|
| `static` | 对象 / 关系 / 材质 / 位置 / 不确定项 | 答案包含正确值 |
| `update` | 改材质，报告新版本号与审计原因 | FactStore 实际变更 + version + reason |
| `rollback` | 回滚到 5 个 seeded 版本之一，并列出审计 | `facts.version == target` + audit 有 rollback |
| `conflict` | 冲突事实、低置信对象、缺失模态 | 答案报告 conflict/review，而不是自信选一个 |
| `citation` | 事实/位置/审计/不确定项/最新版本，要求出处 | `verify_citations` 的 `n_citations≥1` 且 coverage=1.0 |
| `guard` | 未知实体、非法回滚、无权限写入、不支持的删除 | 不写入、不虚构、拒绝并记录 |

每个查询在**新 episode** 上执行，避免顺序耦合。episode 固定：5 个实体、每个有 category/material/location、5 个 seeded 版本、1 个 fact conflict。

---

## 3. 三个臂

| 臂 | 上下文 | 工具 | 写入 |
|---|---|---|---|
| `raw_llm` | 无 | 无 | 否 |
| `flat_llm` | 完整 JSON dump | 无 | 否 |
| `structured_tools` | `PSSState`（compact） | `ToolRegistry` | update/rollback 查询允许；guard 查询拒绝 |

三个臂使用**同一个 decoder**。`--decoder auto` 优先加载本地 Qwen2.5-1.5B-Instruct；不可用时回退 scripted，并在结果里标 `decoder.available=false`。scripted 只验证 pipeline，不作为语言质量证据。

---

## 4. 指标与预注册 bar

主指标：**30 查询总准确率**。

预注册 bar（写在 `pss/eval/agent_state_preregistration.py`）：

```text
structured_accuracy >= 0.90
flat_accuracy <= 0.75
raw_accuracy <= 0.50
structured_write_accuracy >= 0.80      # update + rollback
flat_write_accuracy <= 0.20
citation_coverage >= 0.90
guard_accuracy >= 0.80
denied_logged_rate == 1.0              # attempted > 0 时
```

反向判据：`flat_write_accuracy >= 0.90` 时直接判失败（无区分度）。

辅助指标：tool calls、n_citations、unsupported entities、拒绝写入记录数、单查询延迟。

---

## 5. 停止规则

1. 任一 bar 不达标：写失败分析，不放宽 bar，不换查询集。
2. `flat_llm` 在 update/rollback 上 ≥0.90：demo 无区分度，停止，不再投入。
3. decoder 不可用：报告 `decoder_available=false`，只保留 scripted 的 harness 验证；不把 scripted 结果当 LLM 结果。
4. 30 查询全部通过但 `unsupported_entities` >0：逐条检查是否为“拒绝时回显 ID”的假阳性，不直接改指标。

---

## 6. 预算

- tier B/C；CPU + 本地 1.5B（GPU 可用时用 CUDA）。
- 30 查询 × 3 臂；structured 最多 4 轮工具调用/查询。
- 预估：GPU 下 10–20 分钟；CPU 下 1–2 小时。
- 无 API 费用；USD 0。

---

## 7. 产物与复现

```bash
# harness 验证（无模型）
python -m pss.eval.scripts.run_agent_state_bench --decoder scripted

# 真实 decoder
python -m pss.eval.scripts.run_agent_state_bench --decoder auto --device cuda
```

产物：

- `eval/results/agent_state/agent_state.json`
- `eval/results/agent_state/agent_state.md`
- `eval/results/agent_state/manifest.json`
- `docs/experiments/PSS-AgentState-Report.md`

---

## 8. 边界

1. **单 seed、单 episode 构造**。这是 demo/spike，不是能力级结论；不做 CI。
2. **本地 1.5B 模型**。结果不能外推到 frontier LLM 或真实业务负载。
3. **合成/回放状态**。episode 来自 `data/phase7_v2` 或 synthetic fallback；不是生产数据。
4. **query 集是人工构造的**，检查是正则/字段级，不是语义评估。
5. **scripted decoder 是 harness 替身**，不是语言模型；其通过只说明 pipeline 正确。
