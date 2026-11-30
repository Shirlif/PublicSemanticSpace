# §11.1 1–8 条实验闭环计划（dev，2026-11-30）

> 依据：`docs/plans/PSS-IsaacSim-评测平台设计.md` §11.1
> 平台：RTX 4070 Laptop 8 GB（`device_class=dev`）；Isaac Sim 5.1 已确认可启动（BOOT_OK 19.7 s）
> 原则：只做 1–8 的闭环，不新增研究问题；阻断项写 `TBD(blocked: 原因)` + 待跑命令，不改预注册阈值。

## 背景

§11.1 把“完成评测”的 8 条标准逐条对到当前 dev 产物，硬缺口是第 2、4、7 条；
另有第 1/3/5 条的产物不完整（S4 未跑全 9 变体、S4/S5 单 episode、S6 单 seed、S5 是脚本基线）。

## 目的

在不伪造 official、不改预注册阈值的前提下，把能在 dev 上闭环的条目做完并留下可复核产物；
不能做的条目写清阻断原因与解阻命令。

## 不做什么

- 不跑 official（无 3090 Ti）；不把 dev 数字冒充 official。
- 不改 `eval/prereg_isaac_v1.md` 的阈值/停止规则；只补 official 降采样口径。
- 不为了过 0.70 调 PSS 或改指标；`s1_hard` 的负结果照实报告。
- 不新增 §11.1 之外的实验。

## 任务表

| ID | 任务 | 对应 | 依赖 | 验收标准 | 产物 |
|---|---|---|---|---|---|
| T1 | 冻结 official 降采样口径 | 8 | - | prereg 含 S1–S8 的 official seeds/episodes/变体/故障类/分辨率；无裸 TBD | `eval/prereg_isaac_v1.md` §3 |
| T2 | S4 全 9 变体 + 多种子 + CI | 1,3 | T1 | 9 变体 × ≥3 seeds；每变体 mean/std/95%CI；8 个 delta；spec hash + bundle 路径 | `scorecards/S4_pss_ablation.{json,md}`、`bundles/dev/s4_pss_*` |
| T3 | S5 PSS 在环 10 类故障 | 5,3 | T2 | 10 类各 ≥3 seeds；PSS 在环（非脚本基线）；主表 base_fixed；spec hash + bundle 路径 | `scripts/run_s5_pss.py`、`scorecards/S5_pss.{json,md}` |
| T4 | S6 5 seeds + CI | 3,6 | T1 | seeds 0–4；rollback=1.0；old_forgetting 分报；mean/std/CI；spec hash + bundle 路径 | `scorecards/S6.json`、`bundles/dev/s6_memory/*/seed{0..4}` |
| T5 | frozen_real 主结论 | 2,3 | T1 | `s1_hard` 5 seeds real；IDF1 mean+95%CI；与 0.70/增益门槛逐条判定；其余套件 real 状态与阻断写清 | `scorecards/s1_hard_5seed.{json,md}`、`notes/s1_hard.md` 更新 |
| T6 | 阻断项登记 | 4,7 | - | 第 4/7 条写 `TBD(blocked: 无 3090 Ti / T41)` + 解阻命令；不伪造 official | §11.1 状态表 |
| T7 | 回填与总结 | 全部 | T1–T6 | §11.1 状态表逐条更新；阶段总结含 8 项 | §11.1、`research/runs/pss-isaac-closure/SUMMARY.md` |

## 阻断条件（只有这些停）

- Isaac 启动失败或连续 3 次 episode 崩溃（环境不可用）；
- GroundingDINO 权重/缓存缺失且无法在 10 min 内补齐（关键数据缺失）；
- 任何 official 结论需要 3090 Ti（第 4/7 条）；
- 预算到 80%（6 GPU·h 的 4.8 h）。

## 停止规则

- T1–T6 完成即收口；T7 只回填与总结，不新增实验。
- 任一验收不通过：写死因，标 `fail`/`TBD(blocked: ...)`，不进入下一项。

## 计数与口径

- S4/S5 成功率：episode 级；CI 用 t 近似（n<30）或 bootstrap；配对 delta 按 episode 配对。
- S5 recovery：`注入后仍达成目标 / 注入次数`，按 kind 分报，不报平均数作为主结论。
- S6：rollback exactness 必须 = 1.0；old_forgetting 与 edited 分列。
- 所有表必须带 `device_class=dev`、`spec_hash`、`seeds`、bundle 路径；official 列写 blocked。

## 执行结果（2026-11-30）

| ID | 状态 | 产物 / 说明 |
|---|---|---|
| T1 | ✅ | `eval/prereg_isaac_v1.md` §3.2：S1–S8 official 降采样已冻结 |
| T2 | ✅ | `scorecards/S4_pss_ablation.{json,md}`：9 变体 × 3 seeds，8 个 delta |
| T3 | ✅ | `scripts/run_s5_pss.py` + `scorecards/S5_pss.{json,md}`：10 类 × 3 seeds |
| T4 | ✅ | `scorecards/S6.{json,md}`：5 seeds，rollback 1.000 |
| T5 | ✅ | `s1_hard` 5 seeds real：IDF1 0.5652 ± 0.0311；full − B1/B2 +0.071/+0.073（<0.10）→ FAIL 确认 |
| T6 | ✅ | §11.1 第 4/7 条 `TBD(blocked)` + 解阻命令 |
| T7 | ✅ | §11.1 回填；`research/runs/pss-isaac-closure/SUMMARY.md` |

阻断（不在本次闭环内）：
- 第 4/7 条：无 3090 Ti；official 生成与跨机复算未执行。
- 第 2 条的 S4/S5/S6 real：RT-DETR 在环未实现、S6 未录渲染图。
- 第 2 条的 s1_hard 5 seeds 已完成；剩余 real 缺口是 S4/S5/S6（RT-DETR 在环 / S6 渲染图）。
