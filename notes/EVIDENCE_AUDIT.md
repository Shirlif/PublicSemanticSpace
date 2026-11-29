# P0-L5 证据链审计：论文需人工修改的点

> 审计日期：2026-11-29。范围：`paper/main.tex`、`paper/supplement.tex` 与仓库原始证据。
> **状态（2026-11-29）：8 项已逐条修复**，改动见 `paper/main.tex`、`paper/supplement.tex`、`eval/property_preregistration.md`；`check_claims` 31/31。
> 本文件保留原始审计记录，供复核。

## 汇总

| # | 位置 | 问题 | 仓库原值 / 建议 |
|---|---|---|---|
| 1 | `main.tex:111`、`:762` vs `:588` | 同一 fair-attribution 差值写成 +0.081 与 +0.128 | 原值 +0.128；应统一 |
| 2 | 表 1（`main.tex:493-509`，caption `:508`） | 标 “L0 … (5 seeds)”，数值实为 L1 3-seed 聚合 | `summary.json:388-414`；`l1_runs=3` |
| 3 | `main.tex:705,712`；`supplement.tex:153` | “full 1.000” 是 19/33 valid 子集，整体只有 0.576 | 需补 valid-subset / all-bundle 限定 |
| 4 | `supplement.tex:156` vs `main.tex:731` | “contract-free 0/9” 与 “nine of twelve” 口径冲突 | 正文 nine of twelve 正确；INT=0.667 |
| 5 | `main.tex:686` | tactile 0.067–0.100 未标零样本 | 校准后 k=1 为 0.325–0.400 |
| 6 | `main.tex:811-813` | 说 DINOv2 未接，与运行时默认 DINOv2 冲突 | 应区分 “E11 同宽族比较未接” 与 “运行时默认已接” |
| 7 | `main.tex:471-473`；`eval/property_preregistration.md:122-127` | 预注册写 mixed-effects，实际 two-way ANOVA；Holm–Bonferroni/BH 无实现 | 需实现或显式记录 deviation |
| 8 | `main.tex:611-617,767-770` | 仍把 E3 hybrid 当高噪声最优，未引 F8 反证 | F8：调好固定 dead zone 0.972 > hybrid_diag 0.859 |

---

## 1. +0.081 与 +0.128 不一致

- `main.tex:111`（intro）与 `:762`（discussion）写 graph matcher 比 transformer 高 **+0.081**。
- `main.tex:588`（results/figure）写同一比较为 **+0.128**。
- 仓库原值是 **+0.128**：
  - `docs/architecture/公共语义空间-工作总结-v1.md:17,202,271,277`：PSS 0.930 ± 0.029 vs transformer 0.802 ± 0.008，delta **+0.128**。
  - `docs/experiments/PSS_VS_TRANSFORMER_EXPERIMENT.md:629`：**H0 PASS（历史口径）…… +0.128**。
- `+0.081` 在 `docs/experiments/PSS_VS_TRANSFORMER_EXPERIMENT.md:499` 出现在另一个语境：开放集 AUROC 比 energy 高 **+0.081**。这更像跨语境复制错误，而不是另一套 re-ID 统计。
- 建议：`main.tex:111`、`:762` 改为 **+0.128**；若确实想保留 +0.081，必须给出对应的原始 scorecard 与统计口径。

## 2. 表 1 的 seeds 标注错误

- `main.tex:493-509` 的表 caption 写 **“L0 contract metrics across expert quality (5 seeds)”**。
- 表中 ZCR 为 0.969 / 0.878 / 0.757 / 0.587 / 0.142。
- `scorecards/property/summary.json:388-414` 的 `l1_per_level` 为 0.96875 / 0.87847 / 0.75694 / 0.58681 / 0.14236，逐项四舍五入后与表中数值完全一致。
- 同一文件 `summary.json:2-3` 明确 `l0_runs = 5`、`l1_runs = 3`；`l1_seed0.md` 也显示 L1 的 96 样本真实 embedding 路径。
- 结论：表 1 实际是 **L1 3-seed 聚合**，不是 L0 5-seed。建议二选一：
  - 把 caption 改为 “L1 … (3 seeds)” 并在正文说明 L1 使用真实专家 family；或
  - 换成真正的 L0 5-seed 指标（L0 的 SSR/INT/RBE 不变，但 ZCR 量级不同）。
- 注意：不能只改 seeds 数字而保留 “L0”，否则仍是错误标注。

## 3. “full 1.000” 是 valid 子集

- `reports/claim_gaps/l2_memory_all/REPORT.md:9`：33 个 bundle 上 `full` ID retention = **0.576**。
- 同文件 `:17-25`：只保留 full 有非空 identity trace 的 **19/33** valid bundle，此时 `full = 1.000`、`no_memory = 0.827`、`no_entity = 0.270`。
- `main.tex:705` 的 figure caption 已写 “valid 19/33 bundles”，`:712` 写 “retains 1.000 identity on the valid bundles”，这两处是准确的。
- 但 `supplement.tex:153` 的 C1 行只写 “L2 1.000/0.827/0.270”，没有 valid-subset 限定；正文其它概括处若只写 “full 1.000” 也会过度概括。
- 建议：所有 non-caption 的 “full 1.000” 统一补成 **“full 1.000 on the 19/33 valid bundles; 0.576 over all 33 bundles”**，避免读者把 1.000 当成全量结果。

## 4. contract-free “0/9” 与 “nine of twelve”

- `supplement.tex:156`：C4 行写 **“contract-free 0/9”**。
- `main.tex:731`：写 baseline **“fails nine of twelve contract metrics; PSS passes all twelve”**。
- `reports/claim_gaps/nonpss/metrics.json` 的 `summary.flat`：
  - `INT.mean = 0.6666666666666666`；`SSR = 1.0`、`USR = 1.0`、`LOC = 0.0`。
  - 逐项与 PSS 比较，flat 在 **SRR、INT、RBE、RCR、PCR、AUD、RBE-KB、BAR、MON** 共 9 项失败；SSR/USR/LOC 是持平项。
- 结论：正文的 **nine of twelve 正确**，supplement 的 **0/9 错误**（很可能是把 “9/12” 写反/截断）。
- 建议：`supplement.tex:156` 改为 “contract-free fails 9/12 (INT 0.667); PSS passes 12/12”。

## 5. tactile 0.067–0.100 是零样本

- `main.tex:686`：“Tactile remains limited by the tactile expert (0.067--0.100).”
- `reports/claim_gaps/families/REPORT.md:8-10`：三个 family 的 **zero-shot** tactile ZCR 为 0.067 / 0.067 / 0.100；同一行的 **k=1** tactile 为 0.400 / 0.350 / 0.325。
- 结论：0.067–0.100 是 **零样本**数字；准入校准后 tactile k=1 已到 **0.325–0.400**。只写 0.067–0.100 会让人误以为校准也无效。
- 建议：改为 “zero-shot tactile 0.067--0.100; one-shot calibration recovers it to 0.325--0.400, still below vision”，并保留 “限制来自 tactile expert 本身” 的限定。

## 6. DINOv2 是否接入

- `main.tex:811-813`（Limitations）：**“Only three same-width families are connected. DINOv2, SqueezeNet, and WT-MM are not, because the projection widths differ.”**
- `docs/experiments/PSS-五优先级最终结论.md:226`：**“runtime 默认切到 frozen DINOv2（SmallCNN 为 fallback）；短序列 retention 两者 1.000……”**；`:227` 还写 DINOv2 投影默认 `whiten_dim=96`。
- 这两句说的不是同一层：
  - 论文说的是 **E11 同宽 expert-family 对照** 未接 DINOv2；
  - 文档说的是 **runtime 默认编码器/投影路径** 已接 DINOv2。
- 建议：把 `main.tex:811-813` 改为 “not connected as a same-width family in the E11 comparison” 并补一句 “DINOv2 is the runtime default encoder with its own calibrated projection, but it is not part of the same-width family comparison”。否则审稿人会认为正文与仓库实现直接矛盾。

## 7. 统计模型与多重比较

- `eval/property_preregistration.md:122-127` 预注册的是 mixed-effects model：
  `y ~ expert_quality * architecture * difficulty + (1 | scene) + (1 | seed)`，并要求 marginal R² / conditional R²。
- `main.tex:471-473` 实际写的是 **two-way ANOVA** for descriptive variance decomposition。
- `scorecards/property/anova.md:1` 标题为 **“Two-way variance decomposition”**；`anova.json` 的设计是 `expert_quality × architecture`，replicates=3，没有 scene/seed random effects。
- 多重比较：预注册 `eval/property_preregistration.md:139-140` 要求 primary 用 **Holm–Bonferroni**、exploratory 用 **Benjamini–Hochberg**；在 `pss/`、`eval/`、`scripts/` 中未发现 Holm/Bonferroni/BH 的实现（grep 无命中）。
- 建议（任选其一，但必须显式）：
  - 实现预注册的 mixed-effects + Holm–Bonferroni/BH；或
  - 在 preregistration deviations 表与论文中明确写 “mixed-effects was replaced by two-way ANOVA; multiplicity correction not applied”，并把相关结论降级为 descriptive/exploratory。
- 当前写法会让 “预注册” 的可信度受损，属于高优先级。

## 8. F8 与 E3 hybrid 结论冲突（补充）

- `reports/claim_gaps/relation_gating/REPORT.md:15-16,197`：noise 0.15 时 **tuned fixed dead zone = 0.972**，高于 **hybrid_diag = 0.859**；报告明确写 “E3's hybrid_diag advantage at tau=0.25 is an under-tuned-dead-zone artifact”。
- 论文 `main.tex:611-617,767-770` 仍把 hybrid 描述为高噪声下的改进，且未引用 F8 反证。
- 建议：在关系层结果与 discussion 中加入 F8 限定，写成 “hybrid 的优势在固定 dead zone 调好后消失；当前证据不支持 learned gating 优于调好的几何死区”。`reports/claim_gaps/INDEX.md` 的 E3 行已加更正标注。

---

## 复现方式

```bash
python -m pss.eval.scripts.check_claims
python -m pytest tests/test_check_claims.py -q
```

`notes/claims.json` 中 23 条 claim 覆盖：实体审计、70 帧 retention 0.989、信号分解 +0.117/+0.072/+0.028、开放集 0.993/0.958、P5b 1.000 vs 0.434、planning OOD 1.000 vs 0.924、L2 1.000/0.827/0.270、检测噪声 0.989/0.697、契约 9/12、TMS、active-set 1.2/6.4x/23.6x、retrain 3.18 ms/13.47 s、tactile 零样本与校准值。
