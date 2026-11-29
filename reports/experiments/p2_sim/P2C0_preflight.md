# P2-C0：原生 Isaac preflight

> 日期：2026-11-29
> 目的：确认原生 Isaac 5.1 能在本机生成一条新 bundle，解锁 P2-C
> 环境：`D:\isaac\env`（Python 3.11.13，Isaac Sim 5.1.0），`pss` editable via `pss_repo.pth`

## 命令

```bash
cd D:/PublicSemanticSpace
OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=Y \
  /d/isaac/env/Scripts/python.exe -m pss sim run \
  specs/s1_occlusion.yaml --episodes 1 --seed 0 --device dev \
  --out _external/p2_sim_preflight
```

## 结果

| 项 | 值 |
|---|---|
| bundle | `_external/p2_sim_preflight/dev/s1_occlusion/16ea9f38/seed0` |
| obs_frames | 100 |
| gt_frames | 4800 |
| robot_frames | 0 |
| obs_detections（sim run 后） | **0** |
| obs_detections（`pss detect --tier oracle` 后） | **372**（100 steps / 4 ids） |

## 判定

**P2-C0 通过。** 原生 Isaac 5.1 可以生成新 bundle；P2-C1–C3 解锁。

## 一个关键事实

`pss sim run` **只写 obs/gt，不写检测**。所以 P2-C 的每条新数据都必须接一步：

```bash
python -m pss detect <bundle> --tier oracle
```

这解释了为什么 `bundles/dev/s1_occlusion` 是 0 行、而 `s1_occlusion_oracle` 是 372 行——两者是同一 spec，后者多跑了 detect。

## 环境修复记录

- Isaac env 原先缺 `pandas`；已安装 `pandas 3.1.1` + `tzdata 2026.6`。
- 运行 Isaac 必须带 `OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y`，否则会在 EULA 提示处 EOF。

## 下一步

- P2-C1：`s1_occlusion_20` 扩到 10 seeds（每条 run + detect）；
- P2-C2：新记忆压力 spec；
- P2-C3：s3 OOD 3–5 seeds + 新 predicate。
