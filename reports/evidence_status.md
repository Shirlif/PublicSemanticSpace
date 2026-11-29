# 证据状态表（自动生成）

- 生成命令：`python scripts/evidence_status.py`
- 输出：`reports/evidence_status.md`
- 判定：capability 需要同时满足通道独立、`headroom = 1 - best_single >= 0.05`、`best_single < 0.95`，且来源报告声明 seeds >= 3 与配对检验/CI。
- claim registry（按同一规则派生）：capability=0, mechanism-only=31, pilot=0

> **结论：当前零个 capability（capability = 0）。** 没有任何实验族同时满足“通道独立 + headroom >= 0.05”。routing:contact 数值上 headroom = 0.2400，但 force 是 GT 且 tactile/audio 由接触力派生；distance/material 已饱和（headroom = 0.0000）；其余实验族要么未登记独立通道/headroom 契约，要么只能映射到非独立或饱和的 routing 任务。因此下表所有结论均为 mechanism-only。

## 实验族状态

| 实验族 | capability? | 通道独立? | headroom | 结论 | 依据文件 |
|---|---|---|---:|---|---|
| routing:contact | no | contact: 否（非独立: force(gt), tactile(derived), audio(derived)） | 0.2400 | mechanism-only | `configs/channel_provenance.json`<br>`eval/results/task_routing/summary.json`<br>`reports/headroom.md`<br>`docs/experiments/PSS-TaskRouting-Report.md` |
| routing:distance | no | distance: 否（非独立: geometry(oracle)） | 0.0000 | mechanism-only | `configs/channel_provenance.json`<br>`eval/results/task_routing/summary.json`<br>`reports/headroom.md`<br>`docs/experiments/PSS-TaskRouting-Report.md` |
| routing:material | no | material: 否（非独立: audio(derived), tactile(derived), force(derived)） | 0.0000 | mechanism-only | `configs/channel_provenance.json`<br>`eval/results/task_routing/summary.json`<br>`reports/headroom.md`<br>`docs/experiments/PSS-TaskRouting-Report.md` |
| routing:occlusion | no | occlusion: 是 | 0.0000 | mechanism-only | `configs/channel_provenance.json`<br>`eval/results/task_routing/summary.json`<br>`reports/headroom.md`<br>`docs/experiments/PSS-TaskRouting-Report.md` |
| contact-event | no | 否（force 是 GT；tactile/audio 由接触力派生） | - | mechanism-only | `docs/experiments/PSS-ContactEvent-Report.md`<br>`docs/experiments/PSS-ContactEvent-Coverage.md` |
| boundary | no | n/a（未在 channel_provenance 登记） | - | mechanism-only | `docs/experiments/PSS-Boundary-Report.md`<br>`docs/experiments/PSS-Boundary-Phase4.md`<br>`docs/experiments/PSS-Boundary-Canonical.md` |
| scene | no | n/a（未在 channel_provenance 登记） | - | mechanism-only | `docs/experiments/PSS-Scene-Model-Report.md`<br>`docs/experiments/PSS-Scene-Runtime.md` |
| U6 | no | n/a（未在 channel_provenance 登记） | - | mechanism-only | `docs/experiments/PSS-U6-sim2real-readiness.md` |
| calibration-transfer | no | contact: 否（非独立: force(gt), tactile(derived), audio(derived)）；material: 否（非独立: audio(derived), tactile(derived), force(derived)）；distance: 否（非独立: geometry(oracle)） | 0.0000 | mechanism-only | `docs/experiments/PSS-CalibrationTransfer-Report.md`<br>`configs/channel_provenance.json`<br>`eval/results/task_routing/summary.json`<br>`reports/headroom.md` |
| reid | no | n/a（tracking 未在 channel_provenance 登记；tactile 是输入通道） | - | mechanism-only | `docs/experiments/PSS_VS_TRANSFORMER_EXPERIMENT.md`<br>`docs/experiments/PSS_VS_TRANSFORMER_RESULTS.md`<br>`reports/claim_gaps/tactile_binding/REPORT.md`<br>`reports/claim_gaps/detect_noise/REPORT.md` |

## 来源元信息（自动读取）

| 实验族 | seeds | 配对检验/CI | 说明 |
|---|---:|---|---|
| routing:contact | 6 | no | 读取自 docs/experiments 头部/正文 |
| routing:distance | 6 | no | 读取自 docs/experiments 头部/正文 |
| routing:material | 6 | no | 读取自 docs/experiments 头部/正文 |
| routing:occlusion | 6 | no | 读取自 docs/experiments 头部/正文 |
| contact-event | 3 | no | 读取自 docs/experiments 头部/正文 |
| boundary | 3 | no | 读取自 docs/experiments 头部/正文 |
| scene | 3 | no | 读取自 docs/experiments 头部/正文 |
| U6 | 3 | no | 读取自 docs/experiments 头部/正文 |
| calibration-transfer | 6 | yes | 读取自 docs/experiments 头部/正文 |
| reid | 5 | yes | 读取自 docs/experiments 头部/正文 |

## 说明

- `routing:contact`：headroom 0.2400，但 `force` 是 GT，`tactile`/`audio` 由同一接触力派生，因此没有独立通道，不能升级为 capability。
- `routing:distance` / `routing:material`：best single = 1.000，headroom = 0；`geometry` 是 oracle，`material` 三个通道都由同一 contact solver 派生。
- `routing:occlusion`：通道独立，但 best single = 1.000，headroom = 0（饱和），仍为 mechanism-only。
- `contact-event`：strict 口径下 geometry/tactile/vision 为 0.667/0.667/0.556，force 仍是 GT；fusion 的 +0.229 只在窄 corner（2 seeds）成立，不可外推。
- `boundary`：预注册 `u_boundary_soft` 在 3°+1% 档失败（0.693 < 0.80），canonical 复测同样失败。
- `scene`：H1 为假（3 视角 0.686 vs 1D-64 0.886），按停止规则不采纳 3D 场景层为默认。
- `U6`：预注册最高噪声档 worst-cell 与 delta 两项失败；这是 readiness gap，不是 sim2real 通过。
- `calibration-transfer`：headroom 取 contact/material/distance 的最小值（0.0000，material/distance 饱和）；contact 单独为 0.2400 但通道不独立。kill 条件触发（contact k=20 F1 0.5625 < 0.72）；material 的提升发生在饱和 proxy 任务上，不构成 capability。
- `reid`：同 tactile token 的公平基线把 tracking 差距缩到 1.000 vs 0.988，增益主要来自 tactile 输入而不是 graph 架构；tracking 未登记独立通道/headroom 契约。

不在本表中升级任何 claim：`notes/claims.json` 的 strength 全部为 mechanism-only，由 `python -m pss.eval.scripts.check_claims` 按同一规则复核。
