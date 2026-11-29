# Toolchain check: L2 bundle replay with relations

> bundles: 33 under `bundles\dev`

## Overall

| variant | n | ID retention | switches | reappearance | facts mean | relations mean | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| full | 33 | 0.576 | 0.00 | 0.576 | 0.00 | 137.92 | 1.900 |
| no_memory | 33 | 0.476 | 0.32 | 0.571 | 0.00 | 277.22 | 3.395 |
| no_entity | 33 | 0.156 | 27.33 | 0.121 | 0.00 | 4617.96 | 52.712 |
| no_relations | 33 | 0.576 | 0.00 | 0.576 | 0.00 | 0.00 | 0.914 |

## Valid bundles only

Bundles where the full runtime has a non-empty identity trace
(19 of 33). Zero-retention bundles are excluded
because they carry no identity signal to ablate.

| variant | n | ID retention | switches |
|---|---:|---:|---:|
| full | 19 | 1.000 | 0.00 |
| no_memory | 19 | 0.827 | 0.56 |
| no_entity | 19 | 0.270 | 47.47 |
| no_relations | 19 | 1.000 | 0.00 |

## By bundle group

| group | variant | ID retention | switches | reappearance | facts | relations |
|---|---|---:|---:|---:|---:|---:|
| g1_load | full | 0.000 | 0.00 | 0.000 | 0.00 | 0.00 |
| g1_load | no_memory | 0.000 | 0.00 | 0.000 | 0.00 | 0.00 |
| g1_load | no_entity | 0.000 | 0.00 | 0.000 | 0.00 | 0.00 |
| g1_load | no_relations | 0.000 | 0.00 | 0.000 | 0.00 | 0.00 |
| s1_camera_motion | full | 0.000 | 0.00 | 0.000 | 0.00 | 0.00 |
| s1_camera_motion | no_memory | 0.000 | 0.00 | 0.000 | 0.00 | 0.00 |
| s1_camera_motion | no_entity | 0.000 | 0.00 | 0.000 | 0.00 | 0.00 |
| s1_camera_motion | no_relations | 0.000 | 0.00 | 0.000 | 0.00 | 0.00 |
| s1_camera_oracle | full | 1.000 | 0.00 | 1.000 | 0.00 | 16.00 |
| s1_camera_oracle | no_memory | 0.546 | 1.00 | 0.987 | 0.00 | 21.58 |
| s1_camera_oracle | no_entity | 0.014 | 74.25 | 0.000 | 0.00 | 556.25 |
| s1_camera_oracle | no_relations | 1.000 | 0.00 | 1.000 | 0.00 | 0.00 |
| s1_camera_real | full | 1.000 | 0.00 | 1.000 | 0.00 | 56.10 |
| s1_camera_real | no_memory | 1.000 | 0.00 | 1.000 | 0.00 | 91.76 |
| s1_camera_real | no_entity | 1.000 | 0.00 | 1.000 | 0.00 | 538.60 |
| s1_camera_real | no_relations | 1.000 | 0.00 | 1.000 | 0.00 | 0.00 |
| s1_hard | full | 1.000 | 0.00 | 1.000 | 0.00 | 333.84 |
| s1_hard | no_memory | 1.000 | 0.00 | 1.000 | 0.00 | 357.16 |
| s1_hard | no_entity | 1.000 | 0.00 | 1.000 | 0.00 | 4849.80 |
| s1_hard | no_relations | 1.000 | 0.00 | 1.000 | 0.00 | 0.00 |
| s1_occlusion | full | 0.000 | 0.00 | 0.000 | 0.00 | 0.00 |
| s1_occlusion | no_memory | 0.000 | 0.00 | 0.000 | 0.00 | 0.00 |
| s1_occlusion | no_entity | 0.000 | 0.00 | 0.000 | 0.00 | 0.00 |
| s1_occlusion | no_relations | 0.000 | 0.00 | 0.000 | 0.00 | 0.00 |
| s1_occlusion_20 | full | 1.000 | 0.00 | 1.000 | 0.00 | 723.20 |
| s1_occlusion_20 | no_memory | 0.602 | 1.39 | 0.984 | 0.00 | 1603.87 |
| s1_occlusion_20 | no_entity | 0.011 | 87.37 | 0.000 | 0.00 | 27625.26 |
| s1_occlusion_20 | no_relations | 1.000 | 0.00 | 1.000 | 0.00 | 0.00 |
| s1_occlusion_noisy | full | 1.000 | 0.00 | 1.000 | 0.00 | 192.12 |
| s1_occlusion_noisy | no_memory | 0.920 | 0.70 | 0.945 | 0.00 | 252.18 |
| s1_occlusion_noisy | no_entity | 0.854 | 12.89 | 0.000 | 0.00 | 816.62 |
| s1_occlusion_noisy | no_relations | 1.000 | 0.00 | 1.000 | 0.00 | 0.00 |
| s1_occlusion_oracle | full | 1.000 | 0.00 | 1.000 | 0.00 | 16.00 |
| s1_occlusion_oracle | no_memory | 0.608 | 1.00 | 0.989 | 0.00 | 28.88 |
| s1_occlusion_oracle | no_entity | 0.011 | 92.00 | 0.000 | 0.00 | 710.00 |
| s1_occlusion_oracle | no_relations | 1.000 | 0.00 | 1.000 | 0.00 | 0.00 |
| s1_occlusion_real | full | 1.000 | 0.00 | 1.000 | 0.00 | 25.00 |
| s1_occlusion_real | no_memory | 1.000 | 0.00 | 1.000 | 0.00 | 59.68 |
| s1_occlusion_real | no_entity | 1.000 | 0.00 | 1.000 | 0.00 | 1041.52 |
| s1_occlusion_real | no_relations | 1.000 | 0.00 | 1.000 | 0.00 | 0.00 |
| s2_twins | full | 1.000 | 0.00 | 1.000 | 0.00 | 65.96 |
| s2_twins | no_memory | 1.000 | 0.00 | 1.000 | 0.00 | 74.28 |
| s2_twins | no_entity | 1.000 | 0.00 | 1.000 | 0.00 | 872.52 |
| s2_twins | no_relations | 1.000 | 0.00 | 1.000 | 0.00 | 0.00 |
| s2_twins_oracle | full | 1.000 | 0.00 | 1.000 | 0.00 | 20.50 |
| s2_twins_oracle | no_memory | 0.629 | 1.00 | 0.989 | 0.00 | 33.38 |
| s2_twins_oracle | no_entity | 0.011 | 92.00 | 0.000 | 0.00 | 710.00 |
| s2_twins_oracle | no_relations | 1.000 | 0.00 | 1.000 | 0.00 | 0.00 |
| s3_relations_ood | full | 1.000 | 0.00 | 1.000 | 0.00 | 170.00 |
| s3_relations_ood | no_memory | 1.000 | 0.00 | 1.000 | 0.00 | 170.00 |
| s3_relations_ood | no_entity | 0.020 | 49.00 | 0.000 | 0.00 | 3551.00 |
| s3_relations_ood | no_relations | 1.000 | 0.00 | 1.000 | 0.00 | 0.00 |
| s4_g1_pick_place | full | 0.000 | 0.00 | 0.000 | 0.00 | 0.00 |
| s4_g1_pick_place | no_memory | 0.000 | 0.00 | 0.000 | 0.00 | 0.00 |
| s4_g1_pick_place | no_entity | 0.000 | 0.00 | 0.000 | 0.00 | 0.00 |
| s4_g1_pick_place | no_relations | 0.000 | 0.00 | 0.000 | 0.00 | 0.00 |
| s6_memory | full | 1.000 | 0.00 | 1.000 | 0.00 | 8.00 |
| s6_memory | no_memory | 1.000 | 0.00 | 1.000 | 0.00 | 8.00 |
| s6_memory | no_entity | 0.033 | 29.00 | 0.000 | 0.00 | 124.00 |
| s6_memory | no_relations | 1.000 | 0.00 | 1.000 | 0.00 | 0.00 |

## How to read this

The replay consumes only `obs_detections.parquet`; it never reads GT for
association. GT is used after the fact for scoring. `no_memory` and
`no_entity` are architecture ablations on the same detection stream, so the
difference is the state layer, not perception. `no_relations` should keep
identity intact while `relations_n` drops to zero and `facts_n` stays at
zero unless derived facts are enabled; that is the relation-layer control.
`relations_n` is the cumulative count of distinct state relations at that
frame; ablations that mint fresh IDs (`no_entity`) inflate it by design.
