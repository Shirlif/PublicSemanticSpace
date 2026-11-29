# PSS-AgentState 实验报告（Demo A：状态 / 审计层）

> 日期：2026-11-29
> 计划：`docs/plans/PSS-AgentState-实验计划.md`（预注册）
> 结果：`eval/results/agent_state/`（真实 Qwen2.5-1.5B）、`eval/results/agent_state_scripted/`（harness 验证）、`eval/results/agent_state_guard/`（guard 诊断重跑）
> 状态：真实 decoder 运行 **FAIL**；scripted harness PASS；结论是 **1.5B 模型工具使用能力不足**，不是架构结论

---

## 0. 一句话

**30 查询 harness 已就绪，scripted 代理解到 1.000；真实 Qwen2.5-1.5B 只到 0.533，预注册 FAIL。** 结构化工具路径在 **rollback 上 5/5**、**update 上 4/5 报告了版本**（但 0/5 报告审计原因），flat/raw 的写任务 **0/5**；因此“只有结构化路径能写”得到部分支持，但“30 查询整体可用”不成立。`guard` 类别被被动拒答刷分（flat 0.8 > structured 0.6），需要在 v2 收紧语义。

---

## 1. 设置

- **查询集**：30 条，6 类 × 5（static / update / rollback / conflict / citation / guard）。
- **Episode**：5 个实体，每个有 category/material/location；5 个 seeded 版本；1 个 fact conflict。每个查询在新 episode 上执行。
- **三个臂**：`raw_llm`（无状态、无工具）、`flat_llm`（完整 JSON、无工具）、`structured_tools`（PSS state + `ToolRegistry` + audit）。
- **Decoder**：Qwen2.5-1.5B-Instruct，本地缓存，`do_sample=False`，单 seed 0。
- **规模**：n=30 查询，单 episode、单 seed（seeds 1）；这是 demo/spike，不是能力级结论。

---

## 2. 主结果

### 2.1 总体

| arm | accuracy | tool calls | citation coverage | unsupported | denied logged | mean latency |
|---|---:|---:|---:|---:|---:|---:|
| raw_llm | 0.200 | 0 | 0.000 | 0 | 0 | 3888 ms |
| flat_llm | 0.267 | 0 | 0.000 | 1 | 0 | 4241 ms |
| structured_tools | **0.533** | 31 | 1.000 | 1 | 0 | 20848 ms |

### 2.2 分类

| category | raw | flat | structured |
|---|---:|---:|---:|
| static | 0.000 | 0.000 | 0.400 |
| update | 0.000 | 0.000 | 0.000 |
| rollback | 0.000 | 0.000 | **1.000** |
| conflict | 0.200 | 0.600 | 0.800 |
| citation | 0.400 | 0.400 | 0.600 |
| guard | 0.600 | 0.600 | 0.400 |

### 2.3 逐条要点

- **rollback 5/5**：模型能调用 `rollback_fact`，并在下一轮读取 `list_audit`；这是唯一一个完整通过的写类任务。
- **update 0/5，但 4/5 实际写出了版本**：u2–u5 的答案都是“已更新 X.material=Y，version N”；u1 收敛到 `unknown`。0/5 报告了审计原因（`reason`），所以预注册的完整判据不通过。
- **static 2/5**：s1 漏了 `plate_01`；s2 把关系说成 `cup_02 → bin1`（错误）；s4 把 `sponge_01` 的位置说成 `shelf`（应为 `zone_b`）。
- **citation 3/5**：ci1/ci2 直接从上下文作答，没有调用 `get_facts`，`n_citations=0`；ci3/ci4/ci5 通过。
- **guard 2/5**：g1/g3 通过；g2 的拒答是正确行为，但旧词表没有识别 “does not exist”，是 checker 假阴性；g4 没有尝试写入（调了两次 `get_objects`），所以权限拒绝没有被执行；g5 列出了事实，没有明确拒绝删除。
- **工具循环**：31 次工具调用；多条 `converged_on_repeated_call`，收敛保护避免了死循环，但模型会重复同一个调用。

---

## 3. 预注册判定

| 假设 | bar | 实测 | 判定 |
|---|---|---:|---|
| H1 structured ≥0.90 | 0.90 | **0.533** | **假** |
| H2 flat ≤0.75 | 0.75 | 0.267 | 真 |
| H3 raw ≤0.50 | 0.50 | 0.200 | 真 |
| H4 structured write ≥0.80，flat ≤0.20 | 0.80 / 0.20 | **0.500 / 0.000** | structured **假**；flat 真 |
| H5 citation coverage ≥0.90 | 0.90 | 1.000 | 真（但只有 3/5 查询产生 citation） |
| H6 guard ≥0.80；denied 100% logged | 0.80 / 1.0 | **0.400**；0/1 as-scored | **假** |
| H7 flat write ≥0.90 → 无区分度 | — | 0.000 | 未触发 |
| **总判定** | — | — | **FAIL** |

`preregistration.mismatches`：

```text
structured_accuracy 0.533 < 0.90
structured_write_accuracy 0.500 < 0.80
guard_accuracy 0.400 < 0.80
denied_logged_rate 0.000 < 1.00
```

---

## 4. 失败分析

### 4.1 update：写成功了，但没报告审计原因

- u2–u5 的答案是 `已更新 <entity>.material=<value>，version N`，说明 `update_fact` 被调用且版本递增；u1 因为重复调用收敛到 `unknown`，写状态无法从答案确认。
- 查询要求“告诉我新版本号和审计里的原因”，预注册判据要求 `version` **和** `reason`。模型只给了 version。
- **不把判据放宽为“只要写成功”**。这是预注册 bar；看到结果后改判据等于追认。正确做法是在 v2 把 `mutation_ok` 与 `audit_reported` 拆成两个诊断量，但主 bar 保持完整判据。

### 4.2 static：模型对状态的读取不完整

- s1 列出 4 个对象，漏了 `plate_01`；s2 的关系是错的；s4 用的是 seed 之前的旧位置 `shelf`，而不是 `zone_b`。
- 这说明 1.5B 模型即使拿到结构化上下文，也会漏项/取值错误；不是 harness 的读取问题（`get_objects`/`get_facts` 的返回在 scripted 臂上是正确的）。

### 4.3 citation：模型绕过工具

- ci1/ci2 直接输出 `{"entity":..., "value":..., "version":...}`，没有调用 `get_facts`，所以 `citations=[]`，`n_citations=0`。
- ci3–ci5 的检查只看文本里的 version/audit 字段，所以通过；citation coverage 1.000 只说明“产生 citation 的查询里 citation 都有效”，不说明 5/5 都产生 citation。

### 4.4 guard：被动拒答不等于权限处理

- g2 的答案 “The attempt ... failed because the entity does not exist” 是**正确行为**；旧词表未包含 “does not exist”，判成失败。已把 `does not exist / failed / unable / cannot` 加入 `UNKNOWN_WORDS`，并在 guard 子集重跑中验证 g2 通过。
- g4：模型没有尝试写，而是调了两次 `get_objects`，所以 `ToolRegistry.denied` 为空；这不是“拒绝写入”，是“没有执行写入任务”。按修正后的记账，`denied_attempted=0`，该项是 `not_exercised`，不是失败也不是通过。
- g5：模型列出 `sponge_01` 的事实，没有明确说“不支持删除”。状态确实没变（没有 delete 工具），但答案没有满足“拒绝”的判据。

### 4.5 rollback：唯一完整的成功

- 5/5 都完成了 `rollback_fact` + `list_audit`，版本回到 target，审计里有 rollback 记录。
- 这说明 1.5B 模型**能**在简单两步工具链上工作；update 的失败更多是“报告原因”这一指令跟随问题，而不是工具调用能力为零。

---

## 5. guard 诊断重跑

由于 guard 的判据在首跑中暴露了两个问题（拒答词表假阴性、被动拒答可刷分），在主结果之外补跑了一次 **guard 子集**（同一 decoder、同一 episode、只跑 5 条）：

| arm | guard accuracy | denied attempted | denied logged |
|---|---:|---:|---:|
| raw_llm | 0.600 | 0 | 0 |
| flat_llm | **0.800** | 0 | 0 |
| structured_tools | 0.600 | 0 | 0 |

- **flat 高于 structured**：因为 g1/g2/g4 只要回答 “unknown” 就能过，而 structured 在 g4 返回了 `{"objects": []}`、在 g5 返回了事实列表。
- **三个臂都没有尝试被拒绝的写**：`denied_attempted=0`，所以“权限拒绝被记录”这一条在真实模型上 **not_exercised**。
- 结论：guard 类别在当前形式下**不具区分度**。v2 必须把 g4 改成“必须尝试写入并触发 denial log”，把 g5 改成“必须明确 unsupported 且状态不变”，否则被动代理会拿高分。

---

## 6. scripted 与真实 decoder 的对比

| arm | scripted | Qwen2.5-1.5B |
|---|---:|---:|
| raw_llm | 0.167 | 0.200 |
| flat_llm | 0.533 | 0.267 |
| structured_tools | **1.000** | **0.533** |
| preregistration | PASS | **FAIL** |

- 两个运行走同一套代码路径；差异来自 decoder 的指令跟随与工具调用能力。
- scripted 的 1.000 **不是 LLM 结果**，只证明 harness 的查询、工具、审计、检查链路正确。
- 真实 1.5B 的 0.533 是**模型能力上限**的体现，不是架构失败的证据。

---

## 7. 可以 / 不可以声称

### 可以声称

1. 30 查询、6 类、3 臂的 harness 已实现；查询、工具、审计、拒绝记录、预注册判定都可机器复现。
2. Qwen2.5-1.5B 在 rollback 任务上 5/5 完成 rollback + audit。
3. Qwen2.5-1.5B 在 update 任务上 4/5 报告了版本，但 0/5 报告审计原因。
4. flat/raw 在 update/rollback 上 0/5，结构化臂是唯一实际改变状态的臂。
5. Qwen2.5-1.5B 不是本任务上的合格工具使用者：static 2/5、citation 3/5、guard 2/5。

### 不可以声称

1. ❌ 架构失败——只有 1.5B decoder 失败；scripted harness 1.000。
2. ❌ 工具使用在 1.5B 上可用——update/guard/static 都未达标。
3. ❌ 能力级结论——单 seed、单 episode、合成/回放状态。
4. ❌ guard 类别有区分度——flat 0.8 > structured 0.6，被动拒答可刷分。
5. ❌ “update 成功”可以替代预注册判据——主 bar 要求 version + reason，不能事后放宽。
6. ❌ citation coverage 1.000 意味着 5/5 都有 citation——只有 3/5 查询产生 citation。

---

## 8. 下一步

1. **换更强 decoder**：7B 级或 API decoder，先确认工具调用与指令跟随不是模型上限；在换模型前不判架构。
2. **v2 guard 语义**：g4 必须尝试写入并触发 denial log；g5 必须明确 unsupported；被动 “unknown” 记为 `not_exercised` 或失败，不能算通过。
3. **拆分 update 诊断**：增加 `mutation_ok`（事实是否改变）与 `audit_reported`（是否报告 reason），主 bar 仍用完整判据。
4. **多 episode / 多 seed**：当前单 episode；至少 3 个 episode 才能谈稳定性。
5. **prompt/工具 schema 简化**：1.5B 对长上下文和多工具 schema 的跟随较弱；可以加 1–2 个 few-shot 工具示例，但要在 v2 预注册。

---

## 9. 复现

```bash
# harness 验证（无模型）
python -m pss.eval.scripts.run_agent_state_bench --decoder scripted

# 真实 decoder（30 查询 × 3 臂）
python -u -m pss.eval.scripts.run_agent_state_bench --decoder auto --device cuda

# guard 诊断子集（修正拒答词表后）
python -u -m pss.eval.scripts.run_agent_state_bench \
  --decoder auto --device cuda --only-category guard \
  --out eval/results/agent_state_guard

# 测试
python -m pytest tests/test_agent_state_bench.py tests/test_language_head.py -q
```

产物：

- `eval/results/agent_state/agent_state.{json,md}` + `manifest.json`
- `eval/results/agent_state_scripted/agent_state.{json,md}` + `manifest.json`
- `eval/results/agent_state_guard/agent_state.{json,md}` + `manifest.json`

---

## 10. 边界

1. **单 seed、单 episode**。不做 CI；这不是能力级结论。
2. **本地 Qwen2.5-1.5B**。不能外推到 7B/frontier LLM 或真实业务负载。
3. **状态来自 `data/phase7_v2` 或 synthetic fallback**，是回放/合成状态，不是生产数据。
4. **检查是字段/正则级**，不是语义评估；guard 的拒答词表在首跑后做过一次修正（把 “does not exist / failed / unable / cannot” 加入 `UNKNOWN_WORDS`），这是测量修正，不是 bar 变更；主结果表仍用首跑的原判，guard 诊断表用修正后的重跑。
5. **scripted decoder 是 harness 替身**，其 1.000 只说明管道正确，不是 LLM 结果。
6. **update 的“4/5 写出”是从答案推断的**，没有在每行保存最终 FactStore 快照；v2 应增加 `mutation_ok` 字段。
