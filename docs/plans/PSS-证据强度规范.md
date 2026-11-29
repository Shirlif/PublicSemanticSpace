# PSS 证据强度规范

> 适用范围：`docs/experiments/`、`reports/`、`eval/results/` 下的所有实验结论，以及论文/报告中对这些数字的引用。
> 性质：可执行规范。每条都有判定阈值和检查方式，不是写作建议。
> 工具：`scripts/check_channel_independence.py`、`scripts/report_headroom.py`、`scripts/check_report_metadata.py`。
> 日期：2026-11-29。

---

## 1. 结论分级

每个结论只能落在以下两级之一；报告头必须写出实际级别，不允许隐含升级。

### 1.1 capability evidence（能力证据）

一条结论要标为 capability evidence，以下条件**全部**满足：

| # | 条件 | 判定 |
|---|---|---|
| C1 | 至少 5 个 seeds（≥5 seeds） | 报告头 `seeds:` 列出 seed 列表或 `n_seeds>=5` |
| C2 | 有配对检验或配对 bootstrap CI | 同一批 seeds/样本上做配对；给出效应量与 CI，不能只给均值 |
| C3 | 非饱和 | `headroom = 1 - best_single >= 0.05` 且 `best_single < 0.95` |
| C4 | 通道独立 | 用于结论的通道不是 `gt`/`oracle`，且 `derived_from` 不指向 GT 物理量 |
| C5 | 数据性质允许 | 只有 `real` 数据可以作为真实能力结论；`synthetic`/`proxy` 不能 |
| C6 | 事件级指标事件数足够 | 若使用事件级指标，GT 事件数 `>= 50`；否则只报帧级 |
| C7 | 结果目录有 manifest | `manifest.json` 含 commit、seeds、inputs |

任何一条不满足，结论降为 mechanism-only。C3/C4 的检查由 `check_channel_independence.py` 完成；C1/C2 由 `check_report_metadata.py` 做存在性检查；C5/C6/C7 目前需要人工核对。

### 1.2 mechanism-only（机制结论）

机制结论回答“这个机制在受控条件下是否按设计工作”，不回答“系统具备该能力”。

允许：

- 1–3 个 seeds，或单 seed 的诊断性实验；
- `synthetic`/`proxy` 数据；
- 饱和任务（best single >= 0.95 或 headroom < 0.05）；
- 与 GT 同源的通道，只要明确写出同源关系。

强制：

- 报告头写 `claim_scope: mechanism-only`；
- 正文不得出现“capability”“验证了真实传感器下的能力”“达到 SOTA”“可迁移到真实机器人”等升级措辞；
- 结论动词只能是“表明该机制在此 proxy 上…”“与…一致/不一致”“为后续真实数据实验提供假设”，不能是“证明/成立”。

---

## 2. 报告头强制字段

每份实验报告的第一屏（标题下、正文前）必须包含以下字段。缺任何一项，报告视为未完成。

```markdown
> seeds: 0,1,2,3,4 (5 seeds)
> n: 240 episodes / 1886 test frames / 12 GT events
> data: synthetic | real | proxy
> headroom: 0.24 (best single 0.76; saturated: no)
> claim_scope: capability-evidence | mechanism-only
> provenance: configs/channel_provenance.json
> stats: paired bootstrap CI (10000 resamples, seed 0)
> prereg_deviation: none
```

- `seeds`：实际运行的 seed，不是“计划使用”。
- `n`：样本量必须带单位（episodes / frames / events），事件级和帧级分开写。
- `data`：只能取 `synthetic`、`real`、`proxy`；`proxy` 必须一句话说明 proxy 是什么。
- `headroom`：从 `scripts/report_headroom.py` 的结果抄写，不能手算后不落盘。
- `claim_scope`：见第 1 节。
- `stats`：配对检验/CI 的方法与重采样次数；没有就写 `none`，并把 `claim_scope` 降为 mechanism-only。
- `prereg_deviation`：没有偏差写 `none`；有偏差见第 5 节。

`scripts/check_report_metadata.py --glob "docs/experiments/*.md"` 目前自动检查 `seeds`、`n`、`paired/CI` 三项的存在性；`data`、`headroom`、`claim_scope`、`manifest` 仍由评审人工核对。存在性检查通过不等于字段内容合格。

---

## 3. 事件级指标门槛

- 事件级 F1/precision/recall 只有在测试集 **GT 事件数 >= 50（≥50 GT 事件）** 时才可作为主结论。
- GT 事件数 < 50 时，事件级数字只能放在诊断表，并标注 `diagnostic only (n_gt=<N>)`；主结论必须回到帧级。
- 同一报告不得用帧级数字和事件级数字互相“补绿”：两者结论方向不一致时，按更弱的口径写。

当前 task-routing 的 contact 测试集只有 12 个 GT 事件，因此其 event F1（1.000/0.923 等）只能作诊断，不能写成 contact 的事件级能力证据。

---

## 4. 结果目录与 manifest

每个结果目录（如 `eval/results/<experiment>/`）必须包含 `manifest.json`，至少记录：

| 字段 | 要求 |
|---|---|
| `git.commit` | 产生结果的 commit；工作区 dirty 时必须为 `true` 并在报告中说明 |
| `seeds` | 实际 seed 列表 |
| `inputs` | 每个输入文件的路径 + sha256；缓存/数据缺失要显式记录 `exists: false` |
| `config` | 关键超参（阈值、窗口、模型规模） |
| `created_utc` | 生成时间 |

写 manifest 用 `pss.eval.manifest.write_manifest(out, seeds=..., config=..., inputs=...)`；不要手写。没有 manifest 的结果目录，其数字不得进入报告或论文。

`eval/results/task_routing/summary.json` 的 `cache.seeds` 与 `cache.path` 是良好示例；新增实验必须照此落盘。

---

## 5. 预注册偏差

- 预注册文件（`*_preregistration.py`、`docs/plans/*预注册*.md`、实验计划第 6 节）中的 bar、seeds、指标、排除规则，运行前固定。
- 任何运行中或运行后的改动（加 seed、删任务、改阈值、换指标、排除失败 run）必须在报告头 `prereg_deviation` 和正文“偏差记录”表中写明：改了什么、为什么、改前改后数字。
- **未记录的偏差视为协议违规**：该实验的所有结论自动降为 mechanism-only，且不得作为 capability evidence。
- 不允许在看到结果后放宽 bar。bar 未过就写未过；不能用“补充分析”替换主判定。

---

## 6. 通道独立性

### 6.1 规则

- capability 结论不得使用与 GT 同源的通道。
- `kind` 为 `gt` 或 `oracle` 的通道，直接判 `NOT_INDEPENDENT`。
- `kind=derived` 且 `derived_from` 指向该任务声明的 `gt_quantity_terms`，判 `NOT_INDEPENDENT`。
- 一个任务只要有 `NOT_INDEPENDENT` 通道，并且该任务被声明为 `used_for_capability_conclusion: true`，检查器 exit 1。
- 饱和任务（headroom < 0.05）即使通道独立，也只能写 mechanism-only。

通道来源声明在 `configs/channel_provenance.json`。四个任务、每个可用通道都必须有 `kind`；`derived` 必须写 `derived_from`。新增通道或改提取器时必须同步改这份声明。

### 6.2 工具能做什么、不能做什么

`scripts/check_channel_independence.py` 做两件事：

1. 校验声明的一致性：`kind`、`derived_from` 与任务声明的 `gt_quantity_terms` 是否矛盾；
2. 读结果文件计算 best single 与 headroom，标 `SATURATED` 或 `CAPABILITY-CANDIDATE`。

它**不**做同源发现：不读 rows、不跑相关性、不拟合、不推断两个通道是否共享上游信号。脚本不声称能自动发现同源；声明写错（例如把同源通道写成 `independent_sensor`）时脚本会放过。因此：

- 声明是“事实陈述”，不是脚本的推断结果；
- 同源判断必须对照 `pss/routing/channels.py`、`pss/routing/scenarios.py` 和传感器/仿真代码人工复核；
- 评审时先看声明，再看脚本输出，不能把“脚本没报错”当成“通道独立”。

### 6.3 当前 task-routing 审计结论

按上述声明规则，`python scripts/check_channel_independence.py` 的输出是：

| task | best single | headroom | 判定 | 原因 |
|---|---:|---:|---|---|
| contact | 0.760 | 0.240 | `NOT_INDEPENDENT`，capability-designated，exit 1 | force 是 GT；tactile/audio 由同一接触力合成 |
| distance | 1.000 | 0.000 | `NOT_INDEPENDENT`，mechanism-only | geometry 与 GT 用同一 scene pose + 半径公式 |
| material | 1.000 | 0.000 | `NOT_INDEPENDENT`，mechanism-only | audio/tactile/force 都由同一 contact solver 的 duration/penetration/peak 导出 |
| occlusion | 1.000 | 0.000 | `SATURATED`，mechanism-only | vision/force 与 GT 独立，但 best single 已 1.000 |

结论：当前 task-routing 没有任何一个任务同时满足“非饱和 + 独立通道 + 可作为 capability”的条件。contact 虽然 headroom 0.24，但它的 best single（audio）和融合主通道（force/tactile/audio）都与 GT 同源，因此只能写机制结论；material/distance/occlusion 饱和，也只能写机制结论。该实验的报告头必须写 `claim_scope: mechanism-only`。

---

## 7. 明确禁止的写法

以下写法一律视为证据违规，评审直接退回：

- 单 seed 写成“成立/证明/一致地优于”。
- 6 个 GT 事件（或任何 `n_gt < 50` 的事件级结果）写成事件级能力结论。
- 单 episode / 单场景 / 单次运行写成“系统具备……能力”。
- 用同一接触信号派生的通道互相“验证”，写成多模态独立证据。
- 用 `proxy`/`synthetic` 数据写“真实传感器下……”“可迁移到真实机器人”。
- 用 test 集上挑出的最好臂（oracle selection）当作默认方法的性能。
- 预注册 bar 未过时，用事后补充分析替换主判定。
- 报告头缺 `seeds`/`n`/`data`/`headroom`/`claim_scope` 中任一项。
- 结果目录无 `manifest.json`，或 manifest 的 `dirty=true` 未在报告中说明。

允许的写法是降级后的表述：“在该 proxy 套件、N 个 seeds 上，机制 M 的 F1 为 X；该结果不能区分真实传感器能力，需真实数据复核。”

---

## 8. 工具与执行

```bash
# 1. 通道独立性 + 饱和检查；有 NOT_INDEPENDENT 且用于能力结论时 exit 1
python scripts/check_channel_independence.py

# 2. headroom 报告；只读结果文件，写 reports/headroom.md
python scripts/report_headroom.py --results eval/results/task_routing/summary.json \
    --out reports/headroom.md

# 3. 报告元数据存在性检查；--strict 时有缺失 exit 1
python scripts/check_report_metadata.py --glob "docs/experiments/*.md"
python scripts/check_report_metadata.py --glob "docs/experiments/*.md" --strict

# 一次跑完（任一失败则 make 失败；三个脚本都会执行）
make evidence-check
```

判定口径：

- `check_channel_independence.py`：`FAIL` → exit 1；只有 `SATURATED`/`NOT_INDEPENDENT (mechanism-only)` → exit 0，并打印 `mechanism-only`。
- `report_headroom.py`：`conclusion` 列只写 `capability-evidence` 或 `mechanism-only`；阈值 `headroom >= 0.05` 且 `best_single < 0.95`。
- `check_report_metadata.py`：默认只报告、exit 0；`--strict` 时任一缺失 exit 1。它只查存在性，不查数值正确性。

---

## 9. 提交前检查清单

- [ ] 报告头有 `seeds`、`n`（带单位）、`data`、`headroom`、`claim_scope`、`stats`、`prereg_deviation`。
- [ ] 结论级别与 seeds/CI/独立性/饱和度一致；mechanism-only 没有升级措辞。
- [ ] 事件级指标满足 `n_gt >= 50`，否则标注 diagnostic 并回到帧级。
- [ ] 结果目录有 `manifest.json`（commit + seeds + inputs），dirty 状态已说明。
- [ ] 通道来源已在 `configs/channel_provenance.json` 声明，新增/修改提取器已同步。
- [ ] `python scripts/check_channel_independence.py` 的 NOT_INDEPENDENT 项没有被写成 capability evidence。
- [ ] 预注册偏差已逐条记录；未记录偏差视为协议违规。
- [ ] `python scripts/check_report_metadata.py --strict` 无缺失（或缺失项已在正文说明）。
