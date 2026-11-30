# PSS 实体身份表征重做（photo-level → object-level）

> 日期：2026-12-01
> 触发：S1-Easy 5 seeds 上 PSS full 0.576 < 通用 B2_age150 0.620。
> 根因：`track.appearance` 是单视角 DINOv2 照片向量的 EMA；重认时是在比“两张照片像不像”，
> 不是“两个物体是不是同一个”。同一物体跨视角照片距离 0.54，和不同物体（0.35）同量级。

## 目标

把实体身份从“一张照片的指纹”换成“物体级描述”：

1. **几何**：3D 位置、速度、尺寸/长宽比；
2. **颜色**：归一化颜色直方图（视角不敏感）；
3. **多视角原型库**：每个 track 存 K 个不同视角的 DINOv2 原型，匹配“最像的视角”，
   不再用 EMA 平均；
4. **关系上下文**：世界坐标位置（桌面场景下已是视角无关的先验）；
5. **弃权**：最佳与次佳候选差距过小时，不硬配、不立即建新槽。

## 改动清单

| 文件 | 改动 |
|---|---|
| `pss/isaac/bundle.py` | `DETECTIONS_SCHEMA` 增加 `color_hist` |
| `pss/detect/groundingdino.py` | bbox crop 上算 4×4×4 RGB 直方图 |
| `pss/detect/oracle.py` / `noise.py` | `color_hist=None`（oracle）/ 保留（noisy） |
| `pss/memory/perception.py` | `Observation` 增加 `color`、`aspect`、`bbox_size` |
| `pss/detect/replay.py` | 从 detection row 填 `color`/`aspect`/`bbox_size` |
| `pss/memory/scene_graph/__init__.py` | `Track` 增加 `color`、`aspect`、`prototypes`；save/load |
| `pss/memory/identity.py`（新） | `ObjectIdentityMetric`：pose + color + multi-view appearance + shape |
| `pss/memory/tracking.py` | 用新 metric；prototype bank 更新；ambiguity skip |
| `pss/runtime/variants.py` | 新增 opt-in `identity` 配置（先不替换默认） |

## 评测

- S1-Easy 5 seeds，`frozen_real`，重新检测（带 color_hist）；
- 对照：旧 full 0.5758 / B2_age150 0.6196 / oracle 1.0；
- bar：新表征 IDF1 ≥ 0.62（≥ B2_age150），reappearance ≥ 0.55，duplicate ≤ 0.65；
- 过不了就如实报，不调 bar。

## 不做

- 不改指标、spec、评分口径；
- 不引入学习式 ReID（先用可解释的描述子）；
- 不把 S1-Hard 孪生当主表。
