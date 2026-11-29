# PSS 在仿真环境中的价值与暴露的问题（复盘）

> 日期：2026-11-29
> 计划：无（本文件是复盘，不新增预注册、不改任何 bar、不重跑实验）
> 结果：无新结果；所有数字均转引自下列已有产物
> 状态：复盘完成。只做汇总、分级与外推边界，**不引入新 claim，不进入 `notes/claims.json`**
> 上游：`research/00_contract.md`、`research/closure_report.md`、`docs/experiments/` 下的任务路由 / 校准迁移 / U6 / 五优先级报告

---

## 0. 一句话

**PSS 在仿真里的实用价值，集中在“把架构主张变成可被证伪的假设”；仿真暴露的问题必须分三类读：可迁移的真问题、proxy 自己制造的伪影、评测口径问题。** 当前全部证据为 mechanism-only，`capability=0`；任何把仿真 F1 写成架构能力的读法都不成立。

---

## 1. 范围与读法

本复盘回答两个问题：

1. PSS 这套架构在仿真环境里**已经兑现**了什么实用价值；
2. 仿真环境**暴露了**哪些问题，以及哪些问题只在 proxy 上成立、不能外推。

约定：

- **不重跑、不新增数字。** 每个数字都能在 §7 的来源索引里找到对应文件与段落。
- **证据分级**沿用仓库已有口径（`scripts/evidence_status.py`）：
  - `capability`：需要独立通道 + headroom ≥0.05 + seeds + CI 四证；当前为 **0**。
  - `mechanism-only`：只说明“在这个 proxy 上，把已知机制接进去后指标变成表里的值”。
  - `proxy-artifact-suspect`：失败或成功可能由仿真通道构造方式造成，不能外推到真实传感器。
  - `untested`：没有执行，或执行了但机制未触发（如 abstention）。

---

## 2. 仿真里已经兑现的实用价值

### 2.1 可审计的状态层能被“验证”，而不只是被“声称”

仿真的第一个实用价值，是它给了 GT 与可控回放，因而能把“版本化 / 回滚 / 审计 / 权限”这些状态层主张变成可检查的属性：

| 检查项 | 结果 | 来源 |
|---|---|---|
| rollback 后 audit 完整性 | 修复前 **0.800（4/5）**，修复后 **1.000（5/5）**；`truncated=false`，violations 0 | `PSS-U5b-audit-append-only.md`、第三阶段 §2 |
| rollback 精确性 | exact **True（6/6）** | 同上 |
| `permission_denied` 回滚后保留 | 1 条保留 | 同上 |
| 四档权限 | `read_only / service / operator / admin` 全动作强制检查；拒绝先写审计再抛异常；rollback 仅 admin | `PSS-五优先级最终结论.md` §8.8 |
| 逐层消融 | `no_entity / no_uncertainty / no_audit / no_language` 各自只打掉自己那一层 | 同上 §8（Phase 16） |

Phase 16 的闭环任务表（entity / plan / task / conflict / rollback / citations）：

| variant | entity | plan | task | conflict | rollback | citations |
|---|---|---|---|---|---|---|
| full | yes | yes | yes | yes | yes | 1 |
| no_entity | no | no | no | no | yes | 0 |
| no_uncertainty | yes | yes | yes | **no** | yes | 1 |
| no_audit | yes | yes | yes | yes | **no** | 1 |
| no_language | yes | yes | yes | yes | yes | **0** |

这是仿真才做得干净的归因：真实系统里“回滚失败”与“感知失败”常常纠缠，仿真能把它们分开。

### 2.2 把架构主张变成 property-level 配对检验

`pss/eval/system_probe.py` + `system_scorecard.py` 输出五维体检，且每个非空值绑定来源路径、找不到就写 `TBD(blocked: …)`，不允许占位数字：

| 维度 | 指标 | 当前值 | 来源 |
|---|---|---|---|
| entity | IDF1 / retention / duplicate | **0.879 / 0.901 / 0.222** | system probe（seed 0–2） |
| memory | edited / old / forgetting / rollback | 负对照 full vs no_memory 有区分度 | `scorecards/S6.json` |
| relation | F1 / OOD success | **0.910 / 0.467** | probe + `coverage.json` |
| planning | solvable success | **0.667**（3 个可解布局） | `p5b_closed_loop.json` |
| trust | selective accuracy | **0.819 @ coverage 0.833** | `boundary_bench.json` |
| trust | audit completeness | **1.0** | `u5_fixed/audit_completeness.json` |

记分卡的区分度（`research/closure_report.md` L2）：entity 3、memory 4、relation 2、planning 1、trust 4 项；memory 的区分度来自 **full vs no_memory 负对照**，不是 seed 方差。

这套 harness 本身就是可复用资产：换任何 baseline，都能问“每个架构层是否真的可分离”，而不是只报一个端到端精度。

### 2.3 公平归因：感知不是杠杆，结构与选择才是

只有仿真能把“专家质量”这个混淆变量按住。已有结论：

- **换编码器不是免费提升**：base re-ID **0.997**；DINOv2 plain re-ID **0.963**，校准后 **0.993**，仍低于 base；DINOv2 默认路径的 observation p50 是 **16.7 ms**，SmallCNN 是 **4.7 ms**。
- **没有单一投影头同时最优**：base 最好 re-ID，residual-only 最好开放集（**0.998**），whiten 最好闭集（**0.990**）。
- **typed 关系**：spatial / semantic / tactile F1 = **0.957 / 0.996 / 0.970**；缺 tactile 时 tactile 掉到 **0.483**（没有走捷径）；hybrid re-ID **0.996 / 0.819**，纯学习边 **0.985 / 0.696**。
- **联合训练能跑通但不超成熟 pipeline**：joint re-ID **0.889**、joint_instance **0.922**，分模块 pipeline 是 **0.989–0.997**；联合关系头远低于专门关系头。
- **长历史 fact active-set 仍是负结果**：full **1.000**、hot **0.480**、learned **0.372**。

结论收敛为：**PSS 真正可辩护的价值是“可审计的状态 + 工具 + 选择”，不是“更强的模型”。**

### 2.4 路由/投票层可以进实时预算

`VotingLayer`（calibrated uniform vote）已是默认融合路径，`AuthorityGate` 降为 opt-in（`PSS-TaskRouting-Report.md` §13.3）。纯计算延迟：

| 任务 | 延迟（ms/帧） |
|---|---:|
| contact | 0.054 |
| distance | 0.037 |
| material | 0.728 |
| occlusion | 0.036 |

**边界**：这是 Python gate 的纯计算，不含感知 / IO；真实系统的 5 ms 预算还要加上通道提取。

### 2.5 负结果被机器化，而不是靠自觉

- `scripts/evidence_status.py --check`：10 个实验族全部 `mechanism-only`，`capability=0`，fail-fast gate = independent AND headroom ≥ 0.05。
- `notes/claims.json`：31/31 条 claim 带 `strength`（`capability=0, mechanism-only=31, pilot=0`）。
- `scripts/check_runners_manifest.py`：PASS 37 / EXEMPT 3 / MISSING 0。

这可能是仿真在工程上的最大价值：它逼你把“我拿到 0.99”改写成“这只能算机制记录”。

---

## 3. 仿真暴露出来的问题

### 3.1 可迁移的真问题

#### 3.1.1 同源通道让能力证据整体塌陷

`configs/channel_provenance.json` 已声明：

- contact 的 **force 就是标签量（GT）**，tactile / audio 由同一接触力派生；geometry 是弱但独立的通道（F1 0.10）。
- material 的 audio / tactile / force **全部是同一接触求解器的 proxy**。
- distance 的 geometry 是 oracle；occlusion 的 vision 是渲染 mask。

后果：contact 是唯一非饱和任务（best single 0.76），也是唯一有资格晋升能力证据的任务，但它恰恰**过不了独立性闸门**（标签与特征同源）。这是仿真数据设计的系统性陷阱，不是 PSS 的 bug：**头条 F1 与“架构有能”之间没有逻辑通路。**

#### 3.1.2 硬阈值几何骨架在传感器噪声下崩塌（U6）

CLEVR 关系对，clean-trained 骨架，测试时注入噪声：

| 条件 | overall exact-4 | worst-cell | absence error |
|---|---:|---:|---:|
| clean | 0.996 ± 0.002 | 0.933 ± 0.023 | 0.043 |
| 坐标 σ=0.02 | 0.931 ± 0.002 | 0.418 ± 0.014 | 0.582 |
| 坐标 σ=0.04 | 0.875 ± 0.002 | **0.252 ± 0.006** | **0.743** |
| 3D→2D，5° + 2% | 0.937 ± 0.003 | **0.516 ± 0.010** | **0.484** |

- 机制：dead-zone 边界穿越；absence error 随 `σ_rel / eps` 单调上升（0.35 / 0.71 / 1.41 / 2.83 对应 0.162 / 0.297 / 0.582 / 0.743）。
- 归因：**深度噪声主导**（depth-only 2% worst-cell 0.472），位姿几乎无害（pose-only 5° worst-cell 0.932）。
- 预注册 arm `u_geom_noise` 在最高档两项都失败（worst-cell 0.252 < 0.85；delta −0.681 < −0.10），失败照实保留。
- 关键教训：**overall 被 diagonal（94.8%）托住，掩盖了 near-aligned / absence cell 的崩塌**；clean-trained 硬阈值骨架没有不确定性通道。

这是本复盘里**最可能迁移到真机**的失效模式：真实深度噪声是系统性、随距离增长、边缘失效的，不会比各向同性高斯更有利。

#### 3.1.3 跨任务校准迁移失败（当前 run 的核心负结果）

`PSS-CalibrationTransfer-Report.md`（I1，MuJoCo proxy，tier B）：

| task | per_task | pooled | hier_shrink k=10 | 预注册 bar |
|---|---:|---:|---:|---|
| contact | 0.7626 | 0.6468 | **0.5896** | ≥0.75（**假**） |
| material | 1.0000 | 0.2500 | **1.0000** | ≥0.90（真，但饱和） |
| distance | 1.0000 | 0.9863 | 0.9714 | 不伤害（k=20 越界） |

- **kill 触发**：contact k=20 0.5625 < 0.72；contact 相对 per_task 回退 +0.173；distance k=20 回退 +0.048。
- 机制：源 / 目标 **operating regime 不同**——material 的 tactile/audio 常开（源截距 −13.63 / −16.03），contact 大多数帧关闭；目标 support coverage = **0.000**；类别平衡的 k-shot 把各通道 intercept 拉向不一致方向且不收敛。
- material 的 1.0000 不能过度解读：headroom=0、正帧只有 18 个、ECE **0.3402**（概率并未校准）、三个通道同源。正确措辞是“**校准吸收了源任务校准的尺度/截距偏差**”，不是路由改进、不是通道反转。
- **限定**：这背后有 proxy 成分（见 §3.2.2），不能直接写成“真实机器人上跨任务校准也失败”。但它暴露的真问题是：**“任务先验可迁移”这个隐含假设，在仿真里就不成立。**

#### 3.1.4 reliability 与弃权机制没有兑现

- R2 可靠性估计：contact **geometry 的 R 与误差反相关（−0.32）**、material **tactile 反相关（−0.55）**；known R 只在 contact force 上有跨场景方差。
- R5：`R=0.2` 的 untrusted 标记**压不过尖锐 prior**——contact force 权重仍是 **0.83 @ R 0.30**；untrusted/conflict 下 contact F1 掉到 0.024、distance 0.576、occlusion 0.000。
- missing authority：contact F1 **0.132**、distance 0.971 但 coverage 掉到 0.429、occlusion 全部弃权（正确，force 无信息）。
- abstention：主 gate 的 `tau_w` 在 cal 上找不到 precision≥0.90 且 coverage≥0.90 的阈值，**最终未执行**；R5 的冲突弃权是手动扫 `tau_d`，distance 在 coverage 0.298 时才有 F1 0.780（不弃权是 0.444）。

结论：**“不确定性 → 降级 / 弃权”在工程上还没闭环**；仿真给出了明确的失败边界，这比一个好看的 coverage 数字更有用。

### 3.2 proxy 制造的伪影（不能外推）

#### 3.2.1 饱和任务制造假成功

distance / material / occlusion 的 best single 都是 **1.000**，headroom=0；material 的校准臂到 1.000，但 ECE 0.34，本质是“重定标”。仿真天花板太低，**任何机制都容易显得有效**；这些任务只能做 mechanism-only，不能进入能力结论。

#### 3.2.2 通道合成方式本身在制造结论

- contact 的 tactile/audio 是 near-oracle 派生通道：event 口径上 tactile/audio 都是 1.000，force 0.923；因此 gate 的 event F1 0.923 反而**输给 fixed fusion 1.000**，原因是 gate 按声明先验把 near-oracle 通道压到 0.02–0.06。这测的是 proxy 设计，不是架构优劣。
- 校准迁移的失败也部分源于此：合成通道的“常开 / 关闭”是整齐切换的，真实传感器不会这样。**在把它写成机制结论之前，必须先排除 proxy 伪影。**

#### 3.2.3 clean 条件下的结论不能外推到带噪声的传感器

U3/U3d 的 absence 0.043–0.045 是 clean 几何下的结论；U6 说明坐标噪声达到 `eps` 的约 35% 时 absence cell 就开始明显掉。**不要把 clean 上界当部署能力。**

#### 3.2.4 oracle-like 通道抬高天花板

distance 的 geometry 是 oracle（1.000）、occlusion 的 vision 是渲染 mask（1.000）；这些通道在真实系统里不存在等价物。它们让融合/路由在仿真里“看起来没必要”，也掩盖了真实场景中通道缺失/冲突的代价。

### 3.3 评测层问题

#### 3.3.1 口径能改变结论

同一批数据，换口径就是正/负结果：

| 口径 | 例子 |
|---|---|
| overall vs worst-cell | U6：0.875 vs 0.252 |
| frame vs event | contact：gate 0.770 frame / 0.923 event；fusion 1.000 event |
| headroom | material：per_task 已 1.000，任何“提升”都无法归因 |
| 任务内 vs LOTO | vote：contact 0.763 → 0.647；material 1.000 → 0.250 |

因此报告必须同时给出 headroom、worst-cell、LOTO，而不是只给主指标。

#### 3.3.2 小样本

- contact event test 只有 **12 个 GT 事件**，event F1 已饱和；
- material test 只有 **18 个正帧 / 126 帧**，bootstrap 分辨率很粗；
- seeds 0–5（2 train / 1 cal / 3 test），多数结论是 3 seeds；
- scorecard 的 planning 只有 **3 个可解布局**，0.667 不能当稳定估计。

#### 3.3.3 预注册与实现会漂移

校准迁移首跑把“k=0 的分位对齐”误用到 k>0，导致 material 只有 0.667；靠保留 `results_first_run_always_aligned.json` 才审计清楚。两次运行的总体判定一致（都触发 kill），但这是流程性风险：**仿真不会自动帮你发现“实现偏离了预注册”。**

---

## 4. 判定总表

| 主张 | 判定 | 证据 | 强度 |
|---|---|---|---|
| 状态层可审计、可回滚、权限可强制 | **真** | U5b、Phase 16/24、L1–L9 | mechanism |
| 五维架构指标可区分 | **真（部分）** | probe / scorecard；planning n=3 | mechanism |
| 感知不是杠杆，结构与选择才是 | **真（合成数据上）** | Phase 11/15 | mechanism-only |
| 路由层可进 5 ms 预算 | **真（纯计算）** | TaskRouting §5 | 未含感知/IO |
| 同源通道不能作能力证据 | **真** | `channel_provenance.json` | 方法论 |
| 硬阈值几何对深度噪声脆弱 | **真（CLEVR + 高斯）** | U6 | 部分可迁移 |
| 跨任务校准迁移成立 | **假（本形式）** | CalibrationTransfer | mechanism；proxy 嫌疑 |
| reliability 能在权威不可信时降级 | **假** | TaskRouting R5 | — |
| abstention 可用 | **未执行** | R3/R5 | not exercised |
| 联合训练超过成熟 pipeline | **假** | 五优先级 §3.5 | — |
| sim2real 已通过 | **假 / 未测** | L7 blocked（无硬件） | — |

---

## 5. 可以 / 不可以声称

### 可以声称

1. 在仿真里，PSS 的状态层属性（审计完整性、回滚精确性、权限拒绝、逐层消融隔离）可以被逐条检查并通过。
2. 五维架构记分卡能在负对照下区分 entity / memory / relation / planning / trust 五个维度。
3. 公平归因下，换编码器不带来稳定提升；typed 关系、active-set、结构化输出是更可靠的杠杆。
4. 路由/投票层的纯计算延迟在 0.036–0.728 ms/帧，能进 5 ms 预算（不含感知/IO）。
5. 当前 10 个实验族全部 mechanism-only，`capability=0`；31/31 claims 已分级。
6. 硬阈值几何骨架在深度噪声下 worst-cell 崩塌（0.252 / 0.516），overall 会掩盖它。
7. 跨任务校准迁移在本 proxy 形式上失败，且失败是机制性的（regime mismatch、support 0.000）。
8. reliability 与 abstention 机制在当前实现下没有兑现。

### 不可以声称

1. ❌ 仿真 F1 等于架构能力——所有族都是 mechanism-only，capability=0。
2. ❌ sim2real 已通过——没有真实 RGB-D / 真机 / 传感器标定；L7 R-Gate 因无硬件 blocked。
3. ❌ 跨任务校准在真实机器人上也会失败——失败有 proxy 成分，需先排除 §3.2.2 的伪影。
4. ❌ overall 0.875/0.937 说明几何骨架可部署——预注册指标是 worst-cell / absence。
5. ❌ reliability 加权或 abstention 已可用——R2 有反相关，R5 的 untrusted 压不过 prior，abstention 未执行。
6. ❌ 联合训练已达到成熟 pipeline——0.889–0.922 vs 0.989–0.997。
7. ❌ 本复盘引入了新证据——它只汇总已有数字，不改变任何既有判定。

---

## 6. 对下一轮 run 的含义

当前 run（`pss-task-routing`）停在 **G2a fail**，失败机制是 **regime-aware calibration transfer**，不是投票规则。按预注册停止规则，**不能在同一个 test split 上继续调层级先验或分位对齐来“救”contact**。

可执行的下一步（都必须新预注册 + 新 held-out 划分）：

1. **regime-aware 截距**：按目标 cal 的 base rate 校正，或按通道活跃度（always-on / mostly-off）分层先验；
2. **通道活跃度作为显式协变量**：把“源任务通道常开、目标任务关闭”这种情况写进先验，而不是让共享斜率去吸收；
3. **先排除 proxy 伪影**：在真实或更独立的通道数据上重复最小校准实验——但 L7 因无硬件 blocked，这一步当前不可执行；
4. **U6 线**：噪声感知训练、dead-zone 扫描、per-predicate 不确定性输出——这是在仿真里可执行且结论较可能迁移的方向。

---

## 7. 来源索引

| 来源 | 支撑本复盘的哪部分 |
|---|---|
| `configs/channel_provenance.json` | §3.1.1、§3.2.2 的通道同源声明 |
| `research/closure_report.md` | L1–L9、capability=0、probe 数字、manifest |
| `research/00_contract.md` | 当前 run 的预注册口径与停止规则 |
| `docs/experiments/PSS-五优先级最终结论.md` | §2.1、§2.3、§2.5、§3.2.1、§3.3.2 |
| `docs/experiments/PSS-TaskRouting-Report.md` | §2.4、§3.1.4、§3.2.2、§3.3.1 |
| `docs/experiments/PSS-CalibrationTransfer-Report.md` | §3.1.3、§3.3.3 |
| `docs/experiments/PSS-U6-sim2real-readiness.md` | §3.1.2、§3.2.3 |
| `docs/experiments/PSS-架构上界复核-第三阶段.md` | §2.1 审计修复、U3e/U1c 边界 |
| `docs/architecture/PSS-认知层架构定位.md` | §2 的架构定位与“第 2–3 层”主张 |
| `docs/architecture/PSS-默认系统与系统记分卡.md` | §2.2 的记分卡口径与 TBD 规则 |
| `notes/PAPER_WRITING_MAP.md` | §2.3 的 claim 措辞与强度 |
| `scripts/evidence_status.py`、`notes/claims.json`、`scripts/check_runners_manifest.py` | §2.5 |

---

## 8. 边界

1. **这是复盘，不是实验。** 没有新 seed、没有新预注册、没有改 bar；所有数字转引，若上游报告修订，本文件需同步复核。
2. **没有进入 claim 体系。** 本文件不新增 `notes/claims.json` 条目，也不改变 `evidence_status` 的分级。
3. **没有解决 L7。** 无硬件，真实传感器独立性仍 blocked；本文件不能作为 sim2real 或能力证据。
4. **“真问题 vs 伪影”的分类是判断，不是测量。** §3.1 / §3.2 的归属基于机制分析；其中 §3.1.3 的 proxy 嫌疑最大，§3.1.1 / §3.1.2 相对稳。
5. **部分数字样本很小**：contact event 12 个 GT 事件、material 18 个正帧、planning 3 个可解布局；引用时不要把它们当稳定估计。
