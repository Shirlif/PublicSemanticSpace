# PSS 的价值与适用域（定位复盘 + 三个标杆 demo）

> 日期：2026-11-29
> 定位：价值判断与落地候选，不是实验结果；所有数字转引自既有报告
> 依据：`docs/architecture/PSS-认知层架构定位.md`、`docs/experiments/PSS-五优先级最终结论.md`、`docs/experiments/PSS-TaskRouting-Report.md`、`docs/experiments/PSS-U6-sim2real-readiness.md`、`research/closure_report.md`、`notes/PAPER_WRITING_MAP.md`
> 状态：定位文档。不新增 claim、不改 bar、不进入 `notes/claims.json`

---

## 0. 一句话

**PSS 的价值不在“让模型更聪明”，而在“让系统的状态可信、可查、可回滚、可换专家”。** 这是基础设施价值，不是模型价值；它的证据强度、适用边界和落地路径，都和“刷 SOTA”完全不同。当前最现实的落地不是机器人，而是 **LLM agent 的状态/审计层** 与 **仿真认知层**；机器人领域价值更高，但被独立通道（R-Gate）卡住。

---

## 1. 价值分层

```text
测量层：property-level 评测 + capability 认证   ← 最接近“可发表的方法论”
契约层：专家准入 / 热插拔 / 版本化 KB / 回滚   ← 最接近“工程壁垒”
状态层：实体 / 关系 / 记忆 / 不确定性 / 审计   ← 最接近“产品价值”
```

三层的关系：状态层是差异化，契约层是可组合性的前提，测量层是证伪手段。**没有测量层，架构价值会被感知 F1 淹没；没有契约层，状态层只是又一个单体。**

---

## 2. 已经被证据支持的价值

| 价值 | 证据 | 强度 |
|---|---|---|
| 状态可审计、可回滚 | audit completeness 0.800→**1.000**；rollback exact 6/6；`permission_denied` 回滚后保留；四档权限全动作强制 | 强 |
| 遮挡下身份保持 | 70 帧全遮挡 ID retention **0.989 vs 无状态代理 0.500**；信号分解 tactile +0.117、graph/state +0.072、vision +0.028 | 中 |
| typed 关系 + 精确几何骨架 | spatial/semantic/tactile F1 **0.957/0.996/0.970**；缺 tactile 时 0.483（无捷径）；hybrid 0.996/0.819 vs 纯学习 0.985/0.696 | 中 |
| active-set 记忆 | k=1 + fallback 用 ~1.2 个候选从 0.972 追平 **1.000**；query 条件下长历史 fact 1.000 | 中 |
| 结构化输出 / 工具接口 | flat JSON 0.714 vs 结构化状态+tools **1.000**；update/rollback/audit 只有工具路径能完成；citation 1.000；虚构实体可检出 | 中强 |
| 契约可组合性 | contract-free baseline 8 项契约指标**全 0**；热插拔/版本化 KB/有界推理在 L0/L1 成立；property 指标跨 Q0–Q4 不变 | 中 |
| 低延迟融合 | routing 0.036–0.728 ms/帧 | 强（纯计算） |
| property-level 评测协议 | 五维 scorecard + 负对照 + capability 闸门；10 个实验族全部 mechanism-only | 强（方法论） |

**读法**：强项是“状态层的工程属性”，不是“感知/识别精度”。`capability=0` 说明这些价值目前都是机制级，不是能力级。

---

## 3. 还没有兑现的价值（不能当卖点）

| 声称 | 现状 |
|---|---|
| 噪声下的鲁棒关系 | U6：worst-cell 0.933→**0.252**，absence 0.743；无不确定性通道 |
| 跨任务校准迁移 | contact LOTO 0.647 vs 0.760；material 0.250 vs 1.000 |
| 不确定性→降级/弃权 | R 与误差反相关（−0.32 / −0.55）；untrusted 压不过 prior；abstention 未执行 |
| 专家无关的可插拔 | 未校准专家 vision 0.20 / tactile 0.067（chance 0.167）；准入无强制校准闸门 |
| 能力证据 | `capability=0`；10 个族全部 mechanism-only |
| sim2real | 无真实传感器 / 真机；R-Gate blocked |

这些是架构级缺口（A1/A2/A4/A6），不是“再调调就有”。编号含义：

- **A1**：关系层只输出点估计谓词，没有不确定性通道；
- **A2**：融合层的授权/可靠性语义在数学上压不过先验，且与 `UncertaintyService` 不连通；
- **A4**：跨任务校准没有 regime 身份（task 标签 ≠ operating regime）；
- **A6**：准入契约没有强制校准闸门。

---

## 4. 适配的模块（系统内部）

| 模块 | PSS 提供什么 | 适配度 | 备注 |
|---|---|---|---|
| 实体 / 记忆层 | 持久 ID、生命周期、provenance、retract/revise、active-set | 高 | 已有 70 帧遮挡证据 |
| 关系 / 事实层 | typed relations、版本化 facts、冲突检测、规则派生 | 高 | 分布内强；held-out 需几何兜底 |
| 不确定性 / 信任层 | review/abstain、冲突标记、审计 | 中 | 接口未闭环（A2） |
| 规划层 | goal + operators + 回滚 + 版本化算子 | 中高 | A* 保留；learned heuristic 可选 |
| 输出 / 工具层 | 结构化状态 + 工具 + citation + 权限 | 高 | 尤其对接 LLM |
| 评测层 | 五维 scorecard + 负对照 + capability 闸门 | 高 | 可直接复用 |

---

## 5. 适配的领域（按“现在能不能做”排序）

| 领域 | 为什么适配 | 缺什么 | 现在能做吗 |
|---|---|---|---|
| **LLM agent / RPA 的状态与工具层** | 审计、回滚、权限、结构化状态、citation 正是 runtime 已有的东西；不需要硬件 | 真实 LLM 集成、规模、多租户安全 | ✅ 最快 |
| **仿真 / 数字孪生 / 合成数据** | PSS 作为 Isaac Sim / MuJoCo 的认知层；property-level 评测可直接用 | 与仿真平台工程集成 | ✅ 已有 `pss/isaac`、`pss/sim` |
| **工业检测 / 制造** | 多传感器、换工具、审计追溯、人工复核、错误动作回滚 | 真实传感器、节拍/实时性、安全认证 | ⚠️ 需硬件/合作方 |
| **仓储 / 物流机器人** | 遮挡、长时程、传感器替换、状态恢复 | 真机、导航栈集成 | ⚠️ 需硬件 |
| **医疗 / 临床决策支持** | 审计、回滚、弃权、病例记忆、human-in-the-loop | 领域数据、隐私、合规 | ⚠️ 需合作方 |
| **自动驾驶** | 多传感器融合、事故审计、OTA 换传感器 | 硬实时、功能安全（ISO 26262）、海量数据 | ❌ 不适合主栈；可做审计/监督层 |
| **家庭 / 助老机器人** | 长期记忆、用户偏好、冲突消解、语言接口 | 真实部署、安全 | ⚠️ 长期 |

**排序逻辑**：PSS 最强的是“状态 + 工具 + 审计 + 回滚”，最弱的是“感知 + 实时 + 硬件”。所以先做不依赖感知精度的场景，再向硬件场景迁移。

---

## 6. 三个标杆 demo（killer demo）

### Demo A：LLM agent 的状态 / 审计层（最快，1–2 天）

**场景**：一个工具型 agent 在结构化世界状态上工作——实体、事实、关系都有版本。任务分六类：

1. 静态查询（有哪些对象、什么关系）；
2. 更新事实（update material）；
3. 回滚错误写入（rollback + audit）；
4. 冲突事实下做选择（review/abstain）；
5. 带 citation 的回答；
6. 虚构实体检测（`obj_9999`）。

**基线**：

| 臂 | 描述 |
|---|---|
| raw LLM | 直接问，无状态、无工具 |
| flat JSON | 把状态 dump 成 JSON 塞进上下文，无工具 |
| structured + tools | PSS runtime 的 `explain / update_fact / rollback / verify_answer_entities` |

**已有证据**（7 查询）：flat 0.714、tools **1.000**、citation 1.000；update/rollback/audit 只有工具路径能完成；Qwen2.5-1.5B 本地 0.857（5 tool calls、citations 0、4.0 s/query）。

**最小实验**：

- 把查询扩到 **30 条**（每类 5 条），固定 episode 与 seed；
- 三个臂各跑一遍，同一模型（Qwen2.5-1.5B 或 API decoder）；
- 指标：任务成功率、citation coverage、rollback exactness、虚构实体检出率、permission denial 审计率、延迟；
- 预注册 bar：tools ≥0.90 且 flat ≤0.75；rollback/audit 两类 **只有 tools 能过**；citation ≥0.90；虚构实体检出 ≥0.90；denied 动作 100% 有 audit。

**killer claim**：

> 在 update / rollback / audit 这三类任务上，纯上下文（raw 或 flat JSON）**结构上做不到**；PSS 的状态契约 + 工具路径做到，且每一步可机器验证。

**kill 条件**：如果 flat JSON 在 update/rollback/audit 上也到 ≥0.90，说明 demo 没有区分度；如果 tools 路径 <0.80，说明 harness 还没准备好。

**成本**：tier B/C，CPU + 1.5B 本地模型；无需新数据。

**风险**：1.5B 模型太弱，语言质量会拖累；市场拥挤，必须把差异化钉在“审计/回滚/权限”，不是“回答更准”。

---

### Demo B：仿真认知层 × 专家替换矩阵（北极星实验，1–2 周）

**场景**：固定认知层，替换/退化感知专家，测闭环任务成功率。任务集选“状态必需”的：

- 70 帧遮挡跟踪（ID retention）；
- 关系目标规划（region placement）；
- 冲突事实 + review/abstain；
- 错误写入 + rollback。

专家矩阵 `E`：

```text
编码器：DINOv2 / SmallCNN / 手工描述子 / 缺失
退化：clean / 噪声 / 缺失通道 / 过期或冲突事实
```

**基线**：

| 臂 | 描述 |
|---|---|
| no-state | 无记忆、无审计、无关系的代理 |
| contract-free | 有模块但无契约检查 |
| PSS default | `build_default_runtime()`，VotingLayer + audit |

**已有证据**：70 帧遮挡 0.989 vs 0.500；Phase 16 逐层消融各自打中本层；R5 missing authority contact F1 **0.132**、untrusted **0.024**、occlusion 全弃权。

**记法**：

- `T_state`：状态必需任务集——无状态基线（no memory / no audit / no relations）低于 chance+0.1，完整系统至少高 0.2；
- `S(t,e)`：任务 `t` 在专家配置 `e` 下的闭环成功率，固定 episode 与 seeds；
- 北极星 `N = min_{t,e} S(t,e)`（最坏格，不是平均值）；
- 退化斜率 `slope = dS/dq`，`q` 为专家质量；架构应让 `|slope|` 更小。

**最小实验**：

- 固定 episode / seed，先测 `S(t,e)` 的 **20 个格子**（4 任务 × 5 配置），不追求全矩阵；
- 主指标 `N = min_{t,e} S(t,e)`；辅指标 `slope = dS/dq`（q = 专家质量）、audit completeness、routing 延迟；
- 配对 bootstrap CI，按 episode 聚类；
- 预注册：`N_PSS − N_no_state ≥ 0.15`，且 `S(t, e_best)` 不回退 >0.02。

**killer claim**：

> 在状态必需任务上，换专家/退化专家时 PSS 的成功率下降斜率显著小于无状态/端到端基线；缺失或不可信通道触发 review/abstain，而不是静默崩溃。

**kill 条件**：如果 `T_state` 为空（无状态基线也能解），先补状态必需任务；如果 `N` 在修 A2/A1 后仍无提升，架构价值未被证明。

**成本**：tier B，CPU；复用现有 checkpoint 与 `eval/results/`。

**风险**：仍是 proxy；需要公平的端到端基线；R5 的失败可能先暴露，必须把“失败格”如实报告。

---

### Demo C：工业检测 / 制造的审计与回滚（高价值，需合作方）

**场景**：多传感器检测工位（视觉 + 触觉/力），换工具/换批次，缺陷判定，人工复核，错误分类或错误动作的回滚。

**基线**：纯感知分类器 + PLC 逻辑；无状态、无审计、无回滚。

**PSS 提供**：实体/关系状态、版本化 facts、uncertainty/review、audit trail、四档权限。

**最小实验**（协议，不是现在能跑）：

- 同一批工件，感知基线 vs PSS 包装；
- 指标：缺陷检出率（不得回退）、audit completeness、rollback exactness、review rate、time-to-audit、false-admit rate；
- 预注册：检出率回退 ≤0.02；audit 1.0；rollback exact；review rate 与人工成本可接受。

**killer claim**：

> 同等检测精度下，PSS 提供可审计的决策链与可回滚的状态；纯感知基线没有。

**kill 条件**：没有合作方/硬件，或安全认证成本超过收益，则保持为协议。

**成本**：tier D（当前不可执行）；需要工位、传感器、安全评估。

**风险**：实时性、功能安全、数据隐私；最大的风险是“客户只要精度，不为审计付费”。

---

## 7. 推荐顺序

| 顺序 | Demo | 理由 |
|---|---|---|
| 1 | **A：LLM agent 状态/审计层** | 最快、无硬件、直接复用 audit/rollback/permissions/tools；能在 1–2 天内回答“值不值钱” |
| 2 | **B：仿真专家替换矩阵** | 北极星实验；把“状态层价值”变成可测的 `N` 和 `slope`；1–2 周 |
| 3 | **C：工业检测** | 价值最高，但需要硬件/合作方；等 A/B 证明价值后再谈 |

**如果只能做一件事**：做 A。它不需要新数据、不需要 GPU，而且能把 PSS 与“又一个 LLM wrapper”区分开——区别不在回答质量，而在 **update/rollback/audit 的结构性能力**。

---

## 8. 可以 / 不可以声称

### 可以声称

1. PSS 的状态层属性（审计、回滚、权限、版本化）在仿真与 harness 中可被逐条验证。
2. 在结构化状态 + 工具路径下，update/rollback/audit/citation 可完成；flat context 不能。
3. 70 帧遮挡下持久实体层的 ID retention 显著高于无状态代理（0.989 vs 0.500），但主要信号来自 tactile。
4. PSS 的适配域是“多专家、需审计、需回滚、长时程”的系统，不是“单任务、单传感器、短时程”的精度竞赛。

### 不可以声称

1. ❌ PSS 能提升感知/识别精度——证据明确否定。
2. ❌ PSS 已具备 sim2real 或真机能力——无硬件，R-Gate blocked。
3. ❌ PSS 是通用“更强模型”——联合训练不超分模块 pipeline。
4. ❌ 上述三个 demo 已成功——它们目前是候选方案，A 有初步 harness 证据，B/C 未执行。
5. ❌ 领域适配等于商业可行——工业/医疗还需要安全、合规、成本验证。

---

## 9. 来源索引

| 来源 | 支撑 |
|---|---|
| `docs/architecture/PSS-认知层架构定位.md` | 分层定位、模块职责 |
| `docs/experiments/PSS-五优先级最终结论.md` | 编码器/关系/active-set/语言头/bilevel 证据；Phase 16–24 |
| `docs/experiments/PSS-TaskRouting-Report.md` | R5 missing/untrusted/conflict；abstention；延迟 |
| `docs/experiments/PSS-U6-sim2real-readiness.md` | 噪声下的几何崩塌；not sim2real |
| `docs/experiments/PSS-架构上界复核-第三阶段.md` | 审计修复；U3e/U1c 边界 |
| `research/closure_report.md` | L1–L9 闭环；capability=0；manifest |
| `notes/PAPER_WRITING_MAP.md` | claim 措辞、C6 边界、跨族未校准数字 |
| `pss/runtime/`、`pss/contracts/` | 状态/契约/权限/tools 实现 |
| `pss/eval/system_probe.py`、`system_scorecard.py` | 五维体检 |

---

## 10. 边界

1. **这是定位文档，不是实验。** 三个 demo 是候选方案，只有 A 有初步 harness 证据（7 查询），B/C 未执行。
2. **没有进入 claim 体系。** 不新增 `notes/claims.json` 条目，不改变 `capability=0`。
3. **领域适配是判断，不是市场验证。** 没有客户访谈、成本模型或合规评估；工业/医疗的“适配”只到技术条件层面。
4. **A 的初步证据来自 1.5B 本地模型与 7 条查询**，不能外推到 frontier LLM 或真实业务负载。
5. **B 仍是 proxy**：MuJoCo/CLEVR 合成数据，不能声称 sim2real；`T_state` 是否非空需要用无状态基线实测。
