# S1-Easy 边界时序修复：可见性门控 / 延迟承诺 / 主动纠错

> 日期：2026-12-01
> 触发：误差集中在长遮挡结束、物体刚露头的 1–2 帧；A 未可见时旧 track 被邻居 B 抢走，
> 之后无纠错机制。分辨率是次要因素（56×59 px 仍可分 A/B）。

## 三个机制

### M1 可见性/截断门控
- `Observation.bbox_size` 已有；`Track` 增加 `bbox_area`（EMA）。
- 若观测 bbox 面积 < 轨道历史面积的 55%，或长宽比偏离 >2×，标记 `partial`。
- `partial` 观测不参与 re-ID（或加高代价），避免用半截框的 3D 位姿做身份判断。

### M2 延迟承诺（pending）
- re-ID 命中不立即 `_update`，而是进入 `pending`：保留原 dormant 状态 2 帧。
- 2 帧内若有更优观测（cost 更低）命中同一 track，替换 pending；真物体可夺回。
- 2 帧后仍无更优观测才 commit；commit 时若 cost 过高则丢弃（不激活假 track）。
- pending 观测不新建 track。

### M3 主动纠错（swap）
- 第一遍匹配时记录每条 active track 的 `pre_state`（位置/原型/颜色/匹配 cost）。
- 第一遍后，对未匹配观测，计算到 `pre_state` 的 identity cost；
  若 `new_cost + margin < matched_cost` 且新观测在 pre_pos 的 gate 内，执行 swap：
  - 新观测接管该 track；被顶掉的观测回到未匹配池（新建/待定）。
- 只跑一轮，避免震荡。

## 验收

- S1-Easy 5 seeds，identity 配置；
- bar：IDF1 ≥ 0.65（当前 0.6229），reappearance ≥ 0.62，duplicate ≤ 0.60；
- 至少一个机制单独有效；三者不叠加时也不退化；
- 回归测试全过；默认行为不变（opt-in）。

## 不做

- 不改指标/spec/评分；
- 不跑 720p（用户确认暂不跑）；
- 不引入学习式模型。

## 2026-12-01 尝试结果（负结果）

| 机制 | 配置 | IDF1 | reappearance | 结论 |
|---|---|---|---|---|
| 无（identity 基线） | - | **0.6229** | 0.5943 | 当前最好 |
| M1 面积门 | ratio 0.55 | 0.5252 | 0.3073 | 伤正确匹配 |
| M1 面积门 | ratio 0.30 | 0.5408 | 0.3506 | 同上 |
| M1 面积门 | ratio 0.15 | 0.5451 | 0.3640 | 同上 |
| M1 仅面积、aspect 放宽 | ratio 0.15 | 0.5761 | 0.4327 | 仍伤 |
| M2 pending | 2 帧、刷新、0.6 commit | 0.50–0.51 | 0.17–0.24 | 破坏关联顺序 |

### 为什么 M1 失败

bbox 面积随视角变化 >3×；同一个物体在不同视角下会被判成“截断”，
正确匹配被拒。需要更可靠的可见性信号（渲染侧 mask/遮挡板关系），
而不是 bbox 面积/长宽比的启发式。

### 为什么 M2 失败

把 track 扣在 dormant 2 帧会改变赋值顺序，并让它的观测在 pending 期间
被其它 track 消费；简单每-track 缓冲不足以维持身份，反而制造重复槽。
需要的是**多假设/延迟批量赋值**，不是单 track 的 pending 队列。

### 状态

- M1、M2 默认关闭（`partial_area_ratio=0`、`pending_frames=0`），保留代码与开关；
- identity 基线恢复 0.6229；
- M3（主动纠错/历史 swap）尚未实现；建议改为“轨迹历史 + 延迟批量赋值”，
  或引入渲染侧可见性 mask，而不是继续调 bbox 启发式。

