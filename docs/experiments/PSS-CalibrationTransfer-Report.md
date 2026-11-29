# PSS 跨任务校准迁移（I1）实验报告

> 日期：2026-11-29
> 分支：`p0-evidence-integrity`
> 预注册：`pss/eval/calibration_transfer_preregistration.py`（`preregistered_before_run=true`，`preregistered_at_utc=2026-11-29T06:30:55+00:00`）
> 结果：`eval/results/calibration_transfer/`（`results.json`、`report.md`、`manifest.json`；首跑审计产物 `results_first_run_always_aligned.json`）
> 定位：S2 决策 B（工程/测量路线）的第一步；**mechanism-only，tier B**
> 判定：**不支持**；**kill 条件触发**

---

## 0. 一句话

**在 MuJoCo proxy 上，分层校准先验 + 目标 k-shot 截距收缩把 material 的 LOTO F1 从 0.250 拉到 1.000（配对 bootstrap 95% CI [+0.531, +0.919]，排除 0），但没有修好 contact（0.647 → 0.590，CI [−0.202, +0.110]），并在 k=20 触发 kill（contact 0.5625 < 0.72；contact 相对 per-task 回退 +0.200；distance 回退 +0.048）。因此 I1 在本形式下失败：material 的成功只说明校准估计量能在饱和、近可分的 proxy 任务上重定标，不能说明跨任务校准迁移在唯一非饱和任务 contact 上成立。material 的提升不是来自 audio 的负斜率（目标 train AUC=1.000，k=10 自由斜率为正），no-audio 臂同样到 1.000；它是“校准吸收了源任务校准的尺度/截距偏差”，不是路由规则改进。**

---

## 1. 设计与协议

### 1.1 数据与划分

- 复用 `eval/results/task_routing/rows.json`：**n=138 个 pair-series**，seeds 0–5。
- 划分不变：seeds 0,1 = train；seed 2 = cal；seeds 3,4,5 = test。
- 主任务：contact（18 test pair-series，1886 帧，130 正帧）、material（18 test pair-series，126 帧，18 正帧）。
- 对照任务：distance（24 test pair-series）、occlusion（9 test pair-series）。
- LOTO：对每个目标任务，源任务是另外三个任务的 train/cal；test 只在最终评估一次。

### 1.2 四个臂

| 臂 | 校准估计量 | 目标标签 | 阈值选择 |
|---|---|---|---|
| `per_task` | 目标 train 上每通道 1D logistic（现状） | 是 | 目标 cal |
| `pooled` | 源任务 pooled train 上每通道 1D logistic（R4b 现状） | 否 | 源 cal |
| `hier_shrink` | 源任务共享斜率 + 每任务随机截距；k=0 用无标签目标分位对齐；k>0 用目标 cal 的 k 个标注帧做截距 MAP 收缩，斜率保持共享 | k>0 是；k=0 否 | k=0 源 cal；k>0 目标 cal |
| `quantile_k0` | pooled 校准 + 无标签目标分位对齐 | 否 | 源 cal |

- k ∈ {0, 5, 10, 20}，**k 是目标 cal split 的标注帧数**（material cal 只有 42 帧，所以只能按帧计）。
- 投票始终是 uniform vote；只改校准估计量，不改投票规则、不改通道集。
- k-shot 采样是确定性的、类别平衡的、按 scenario 轮转的；这是首跑前固定的协议。

### 1.3 拟合 / 选择 / 评估

- 所有校准、阈值、k-shot 截距只用 train/cal 拟合或选择；test 只评估一次。
- `per_task` 与 `hier_shrink`（k>0）的阈值在目标 cal 上选；`pooled`、`quantile_k0`、`hier_shrink`（k=0）不碰目标标签，阈值在源 cal 上选。
- k>0 的阈值选择使用了整个目标 cal（包含 k 个标注帧），这是对 k-shot 臂**偏乐观**的协议，已在预注册中声明。
- 层级超参数预注册固定：共享斜率先验均值 1.0、ridge 0.25；源截距 ridge 0.02；目标截距先验 sd 下限 1.5、上限 5.0；分位层数 99、1–99%。

### 1.4 统计

- 主 delta = `hier_shrink` k=10 减 `pooled`，按 test `scenario_id` 做配对 cluster bootstrap，2000 次重采样，95% percentile CI；CI 排除 0 才算支持。
- 同时报告每 test seed 的 F1 mean ± std，以及 cluster bootstrap 的 mean ± std（表格中均给出）。
- 2000 次 bootstrap 的离散 F1 分辨率有限；18 个正帧的 material 尤其如此。

### 1.5 预注册判据

- 主判据：material LOTO F1 ≥ 0.90（pooled 基线 0.250）；contact LOTO F1 ≥ 0.75（pooled 基线 0.647）。
- 不伤害：任一任务相对 `per_task` 校准回退 > 0.03 判失败。
- kill（k=20）：material < 0.60 或 contact < 0.72，或任一任务相对 `per_task` 回退 > 0.03。
- 零样本：`hier_shrink` k=0 若也过两条 bar，才可声称零样本迁移；否则结论限定为部署时 k-shot 重拟合。

### 1.6 协议修正（审计）

首跑实现了“k>0 也先做分位对齐、再拟合 MAP 截距”。这与 I1 的写法不一致：I1 只把分位对齐定义为 **k=0 的退化**。诊断显示，material 的 tactile/audio 目标分数落在源 support 之外（目标 logit 0.93–2.31，源 contact support −9.21–0.69），分位映射把它们压成常数，material 首跑只有 0.667。修正后 k>0 直接在原始 logit 上拟合截距。

- 未改任何 bar、超参数、臂或判定规则。
- 首跑结果保留在 `results_first_run_always_aligned.json`；首跑同样是“不支持 + kill 触发”（material 0.667、contact 0.627），所以最终判定不依赖这次修正。
- 本报告的主结果是修正后的、符合预注册机制的运行。

---

## 2. 结果

### 2.1 主表（contact / material）

F1 是 frame-level pooled 值；`seed mean±std` 是 3 个 test seed 的均值/标准差；`boot mean±std` 是 2000 次 cluster bootstrap 的均值/标准差；coverage 恒为 1.0（投票无弃权）；support 是测试帧落在参考分布 1–99% 分位内的比例。

| task | arm (k) | F1 | seed mean±std | boot mean±std | ECE | coverage | support |
|---|---|---:|---:|---:|---:|---:|---:|
| contact | per_task | 0.7626 | 0.7658±0.0936 | 0.7570±0.0585 | 0.1844 | 1.000 | 0.981 |
| contact | pooled | 0.6468 | 0.6367±0.1197 | 0.6378±0.0786 | 0.1875 | 1.000 | 0.000 |
| contact | hier_shrink k=0 | 0.6531 | 0.6421±0.0697 | 0.6459±0.0830 | 0.1047 | 1.000 | 0.000 |
| contact | hier_shrink k=5 | 0.5813 | 0.5655±0.1231 | 0.5775±0.0925 | 0.1160 | 1.000 | 0.000 |
| contact | hier_shrink k=10 | 0.5896 | 0.5791±0.0877 | 0.5862±0.0909 | 0.1452 | 1.000 | 0.000 |
| contact | hier_shrink k=20 | 0.5625 | 0.5494±0.1133 | 0.5582±0.0905 | 0.1221 | 1.000 | 0.000 |
| contact | quantile_k0 | 0.2422 | 0.2389±0.0594 | 0.2659±0.1141 | 0.3624 | 1.000 | 0.000 |
| material | per_task | 1.0000 | 1.0000±0.0000 | 0.9990±0.0316 | 0.2882 | 1.000 | 0.952 |
| material | pooled | 0.2500 | 0.2500±0.0000 | 0.2529±0.0962 | 0.5260 | 1.000 | 0.000 |
| material | hier_shrink k=0 | 0.0000 | 0.0000±0.0000 | 0.0000±0.0000 | 0.1257 | 1.000 | 0.000 |
| material | hier_shrink k=5 | 1.0000 | 1.0000±0.0000 | 0.9990±0.0316 | 0.3274 | 1.000 | 0.000 |
| material | hier_shrink k=10 | 1.0000 | 1.0000±0.0000 | 0.9990±0.0316 | 0.3402 | 1.000 | 0.000 |
| material | hier_shrink k=20 | 1.0000 | 1.0000±0.0000 | 0.9990±0.0316 | 0.2585 | 1.000 | 0.000 |
| material | quantile_k0 | 0.0000 | 0.0000±0.0000 | 0.0000±0.0000 | 0.1429 | 1.000 | 0.000 |

### 2.2 对照任务（distance / occlusion）

| task | arm (k) | F1 | seed mean±std | boot mean±std | ECE | support |
|---|---|---:|---:|---:|---:|---:|
| distance | per_task | 1.0000 | 1.0000±0.0000 | 1.0000±0.0000 | 0.0385 | 0.976 |
| distance | pooled | 0.9863 | 0.9864±0.0118 | 0.9867±0.0091 | 0.0926 | 1.000 |
| distance | hier_shrink k=0 | 0.9429 | 0.9430±0.0117 | 0.9423±0.0250 | 0.2117 | 1.000 |
| distance | hier_shrink k=5 | 0.9714 | 0.9710±0.0251 | 0.9712±0.0199 | 0.2484 | 1.000 |
| distance | hier_shrink k=10 | 0.9714 | 0.9710±0.0251 | 0.9712±0.0199 | 0.2131 | 1.000 |
| distance | hier_shrink k=20 | 0.9524 | 0.9526±0.0428 | 0.9528±0.0180 | 0.2548 | 1.000 |
| distance | quantile_k0 | 0.8571 | 0.8571±0.0000 | 0.8571±0.0000 | 0.0594 | 1.000 |
| occlusion | per_task | 1.0000 | 1.0000±0.0000 | 1.0000±0.0000 | 0.2449 | 1.000 |
| occlusion | pooled | 1.0000 | 1.0000±0.0000 | 1.0000±0.0000 | 0.2143 | 0.571 |
| occlusion | hier_shrink k=0 | 0.0000 | 0.0000±0.0000 | 0.0000±0.0000 | 0.2905 | 0.571 |
| occlusion | hier_shrink k=5 | 1.0000 | 1.0000±0.0000 | 1.0000±0.0000 | 0.2396 | 0.571 |
| occlusion | hier_shrink k=10 | 1.0000 | 1.0000±0.0000 | 1.0000±0.0000 | 0.2470 | 0.571 |
| occlusion | hier_shrink k=20 | 1.0000 | 1.0000±0.0000 | 1.0000±0.0000 | 0.2451 | 0.571 |
| occlusion | quantile_k0 | 0.0000 | 0.0000±0.0000 | 0.0000±0.0000 | 0.2899 | 0.571 |

### 2.3 配对 bootstrap CI

| task | comparison | delta | 95% CI | 排除 0 |
|---|---|---:|---|---|
| material | hier k=10 − pooled | +0.7461 | [+0.5312, +0.9189] | 是 |
| contact | hier k=10 − pooled | −0.0516 | [−0.2021, +0.1096] | 否 |
| contact | hier k=10 − per_task | −0.1709 | [−0.3019, −0.0466] | 是（更差） |
| material | hier k=10 − per_task | +0.0000 | [+0.0000, +0.0000] | 否（打平） |
| distance | hier k=10 − per_task | −0.0288 | [−0.0746, +0.0000] | 否 |
| distance | hier k=20 − per_task | −0.0472 | [−0.0833, −0.0137] | 是（更差） |
| material | quantile_k0 − pooled | −0.2529 | [−0.4687, −0.0811] | 是（更差） |
| contact | quantile_k0 − pooled | −0.3718 | [−0.5821, −0.0727] | 是（更差） |

### 2.4 假设判定

| 假设 | 判定 | 观测 |
|---|---|---|
| H1 material bar ≥0.90 | **真** | 1.0000（k=10） |
| H2 contact bar ≥0.75 | **假** | 0.5896（k=10） |
| H3 不伤害（四任务相对 per_task 回退 ≤0.03） | **假** | contact 回退 +0.1730；k=20 时 distance 回退 +0.0476 |
| H4 零样本（k=0 也过两条 bar） | **假** | material 0.0000；contact 0.6531 |
| H5 主 delta 配对 CI 均排除 0 | **假** | material 排除 0；contact 不排除 0 |
| 总判定 | **不支持** | kill 触发：contact k=20 0.5625 < 0.72；contact 回退 +0.200；distance 回退 +0.048 |

---

## 3. 失败分析

### 3.1 contact：源任务先验的 operating regime 不匹配，加上类别平衡的 k-shot

contact 是唯一非饱和任务（per_task 0.7626，best single 0.760），也是唯一真正需要跨任务迁移的任务。它失败了，原因不是投票规则，而是源任务的通道处于不同的 operating regime：

- contact 的 tactile/audio 源任务是 material。material 的这两个通道是**常开**的（正类分数 0.90/0.998，负类也可到 0.86/0.977），源截距均值分别是 −13.63 和 −16.03，先验 sd 被下限固定在 1.5。
- contact 的 tactile/audio 大多数帧是**关闭**的（score=0）。目标需要的截距与 material 的 extreme intercept 相差很大，而 k-shot MAP 在 k=10 时只能移动大约 2–3 个单位。
- 同样，contact 的 geometry 源任务 distance 是近 oracle（1.000），force 源任务 occlusion 是弱通道；共享斜率（force 3.98、tactile 6.59、geometry 3.58、audio 3.14）和目标截距都在源域的尺度上，不能直接套到 contact 的事件 onset 上。
- k-shot 采样按类别平衡，每 k 个帧里约一半是正帧；contact cal 的真实正率是 **54/646 = 8.4%**。这使每个通道的 MAP 截距被正类过采样拉偏，而且各通道偏移不一致，uniform vote 的平均被扭曲。截距随 k 不稳定：k=5/10/20 时 force 为 4.97/12.06/19.17，tactile 为 −9.18/−5.52/−15.88，audio 为 −11.53/−6.86/−3.02。test F1 随 k 从 0.581（k=5）到 0.590（k=10）再到 0.563（k=20），没有收敛迹象。
- 结果是 `hier_shrink` 在 contact 上不仅没有超过 pooled（0.647），还低于它（0.590），远低于 per_task（0.763）。contact 的 support coverage 为 0.000：目标 contact 的至少一个通道几乎总是落在源 train 的 1–99% 分位之外，这是 regime mismatch 的直接信号。

### 3.2 distance：k=20 的 no-harm 越界

distance 已经被 pooled 校准解决（0.986，per_task 1.000，headroom 0）。`hier_shrink` 在 k=10 时 0.9714（回退 0.0286，刚好在 0.03 内），k=20 时 0.9524（回退 0.0476，越界）。这不是 distance 变难，而是层级先验对一个已饱和任务过度正则化：k 越大，类别平衡的截距 MAP 越偏向 cal 采样分布，而不是自然 base rate。它独立触发了“任一任务回退 >0.03”的 kill 条款。

### 3.3 k=0：分位对齐在 support 不重叠时坍缩

`hier_shrink` k=0 与 `quantile_k0` 在 material 和 occlusion 上都是 0.000，在 contact 上也低于 pooled。原因是无条件分位对齐假设目标与源分数的 support 重叠：

- material tactile：目标 logit 0.93–2.31，源 contact support −9.21–0.69；目标全部落在源 99% 分位之外，映射被压到源上端（或源下端的零质量区），信号被抹平。
- occlusion vision：源 distance vision 与目标 occlusion vision 的分布也不同，映射同样坍缩。
- distance 因为 geometry/vision 的 support 重叠，k=0 还能到 0.943，但仍低于 pooled 0.986。

因此零样本迁移（H4）不成立；不能把 k=0 的结果写成“无需标注的跨任务校准”。

### 3.4 material：成功，但不能过度解读

material 的 1.000 是真实的 frame-level F1，但有四个削弱因素：

1. **headroom 为 0**：per_task 校准本来就是 1.000；material 是饱和任务。
2. **正帧极少**：test 只有 18 个正帧（126 帧、18 个 pair-series），F1 的 bootstrap 分辨率很粗。
3. **概率并未校准**：hier k=10 的 ECE 是 0.3402，远高于 per_task 的 0.2882；F1=1.000 只说明排序/阈值对了，不说明概率可信。这正是“frame-level F1 主指标”的局限。
4. **通道同源**：audio/tactile/force 都是从同一套 MuJoCo 接触力学合成的 proxy（见 `configs/channel_provenance.json`），不构成真实传感器或能力证据。

---

## 4. 归因：material 的提升来自什么

预注册要求：若 material 的提升来自把 audio 的负斜率吸收进校准，必须写成“校准吸收了通道反转”，不能写成“路由改进”。

本次的诊断结论是：**没有出现 audio 负斜率，提升也不是路由改进**。

| 诊断 | 值 |
|---|---|
| material audio 目标 train AUC | 1.000 |
| material audio 源 train AUC（contact） | 0.893 |
| audio 层级源斜率 | +0.4415 |
| audio k=10 自由斜率（目标 cal） | +32113.6（正） |
| audio 符号反转 | 否 |
| k=10 去掉 audio 的 F1 | 1.0000 |
| full − no_audio | 0.0000 |

- material 的音频通道在 train 上与标签是**正相关**（AUC 1.000）；0.250 的 pooled F1 来自源 contact 的 audio 校准（接近分离导致的巨大斜率/截距）被错误地套到 material，而不是通道本身反转。
- 去掉 audio 后 `hier_shrink` k=10 仍然是 1.000，audio 的边际贡献为 0。提升来自 tactile/force 的截距/尺度重估，加上 uniform vote 在阈值处的重新对齐。
- 正确措辞：**“校准吸收了源任务校准的尺度/截距偏差”**。不是“路由改进”，不是“通道反转”，也不是“新融合规则”。
- 若未来在真实数据上出现 audio 负斜率，按预注册口径只能写成**“校准吸收了通道反转”**，不能写成路由/能力改进。

---

## 5. 限定

- **MuJoCo proxy，tier B。** 这是仿真代理，不是真实机器人/传感器数据。
- **通道与 GT 同源。** `configs/channel_provenance.json` 已声明：contact 的 force 是 GT 量，tactile/audio 由同一接触力派生；material 的 audio/tactile/force 都是同一接触求解器的 proxy；distance 的 geometry 是 oracle；occlusion 的 vision 是渲染 mask。因此本报告的任何数字都不能作为通道独立性、真实传感器或能力证据。
- **contact 是 capability-designated 且未通过独立性闸门**；material/distance/occlusion 是饱和任务（best single 1.000），只能做 mechanism-only。
- **样本小。** 6 个 seeds；contact/material 各 18 个 test pair-series；material 只有 18 个正帧。配对 bootstrap 的 CI 已经反映了这部分不确定性，但离散 F1 的分辨率有限。
- **k-shot 阈值协议偏乐观。** k>0 的阈值在包含 k 个标注帧的目标 cal 上选；结论只能支持“部署时少量标注重拟合”的可行性，不能支持更严格的 held-out 标注预算。
- **没有能力 / SOTA / 零样本主张。** 唯一允许的读法是：在这个 proxy 上，把已知的校准迁移机制接到 routing vote 后，LOTO 指标变成表中的值。
- **kill 已触发。** 按 `research/03_decision_B.md` 和 I1 的 kill criterion，本线在本形式下停止；不应在同一个 test split 上继续调层级先验或分位对齐来“救”contact。

---

## 6. 结论与下一步

1. **I1 未通过预注册判据。** material 单任务成功（1.000，CI 排除 0），但 contact 失败（0.590 < 0.75）并触发 kill；no-harm 也被 contact 和 distance(k=20) 破坏。总体判定：不支持。
2. **material 的成功不能外推。** 它是饱和、近可分、同源 proxy 上的校准重定标；且 F1=1.000 与 ECE=0.340 并存，说明概率校准并没有被修好。
3. **contact 的失败是机制性的，不是调参问题。** 源任务与目标任务的通道 operating regime 不同（material 常开 vs contact 关闭），无条件层级先验 + 类别平衡 k-shot 无法把截距搬到目标域。要修它需要新的先验设计（regime-aware 截距、按目标 cal base rate 校正、或按通道活跃度分层），那是新的机制，必须重新预注册并在新的 held-out 划分上评估，不能在本 test split 上继续试。
4. **工程默认不变。** `per_task` 校准在 contact 上仍是 0.763，pooled 是 0.647；在没有可靠目标标签时，源任务先验不是安全的默认。routing 的默认融合路径不应因本次结果改变。
5. **对决策 B 的意义。** 本 run 的终点是一个可复现、可审计的负结果 + 一个诚实的失败记录；它没有产出 G3 级“工程臂达标”的结论。material 的单点成功可以作为“校准估计量在饱和任务上可重定标”的机制记录，但不能写成 SOTA 或能力改进。

---

## 7. 复现

```bash
python -m pytest tests/test_calibration_transfer.py -q
python -m pss.eval.scripts.run_calibration_transfer \
  --rows eval/results/task_routing/rows.json \
  --out eval/results/calibration_transfer
```

- 预注册：`pss/eval/calibration_transfer_preregistration.py`
- 实现：`pss/routing/calibration_transfer.py`
- runner：`pss/eval/scripts/run_calibration_transfer.py`
- 结果与 manifest：`eval/results/calibration_transfer/`
- 首跑审计：`eval/results/calibration_transfer/results_first_run_always_aligned.json`

---

## 附录 A：首跑（always-align）审计

首跑在 k>0 时也先做分位对齐，再拟合 MAP 截距。结果：

| task | per_task | pooled | hier k=10 | 判定 |
|---|---:|---:|---:|---|
| contact | 0.7626 | 0.6468 | 0.6267 | 未过 bar |
| material | 1.0000 | 0.2500 | 0.6667 | 未过 bar |

首跑同样触发 kill（contact k=20 0.6425 < 0.72；contact 回退 +0.120；material 回退 +0.333）。修正为“k=0 分位对齐、k>0 原始 logit 截距 MAP”后，material 到 1.000、contact 仍失败。两次运行的总体判定一致：**不支持**。首跑产物保留，便于审计这次实现修正没有改变 bar、超参数、臂或判定规则。
