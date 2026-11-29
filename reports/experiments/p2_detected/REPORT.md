# P2-A: oracle detection completion

> bundles: 14 under `bundles\p2_detected`

## Overall

| variant | n | ID retention | switches | reappearance | facts mean | relations mean | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| full | 14 | 1.000 | 0.00 | 1.000 | 0.00 | 8.86 | 0.566 |
| no_memory | 14 | 0.940 | 0.14 | 0.998 | 0.00 | 10.18 | 0.500 |
| no_entity | 14 | 0.061 | 25.80 | 0.000 | 0.00 | 148.84 | 1.859 |
| no_relations | 14 | 1.000 | 0.00 | 1.000 | 0.00 | 0.00 | 0.447 |

## Valid bundles only

Bundles where the full runtime has a non-empty identity trace
(14 of 14). Zero-retention bundles are excluded
because they carry no identity signal to ablate.

| variant | n | ID retention | switches |
|---|---:|---:|---:|
| full | 14 | 1.000 | 0.00 |
| no_memory | 14 | 0.940 | 0.14 |
| no_entity | 14 | 0.061 | 25.80 |
| no_relations | 14 | 1.000 | 0.00 |

## By bundle group

| group | variant | ID retention | switches | reappearance | facts | relations |
|---|---|---:|---:|---:|---:|---:|
| g1_load | full | 1.000 | 0.00 | 1.000 | 0.00 | 0.00 |
| g1_load | no_memory | 1.000 | 0.00 | 1.000 | 0.00 | 0.00 |
| g1_load | no_entity | 0.100 | 9.00 | 0.000 | 0.00 | 0.00 |
| g1_load | no_relations | 1.000 | 0.00 | 1.000 | 0.00 | 0.00 |
| s1_camera_motion | full | 1.000 | 0.00 | 1.000 | 0.00 | 16.00 |
| s1_camera_motion | no_memory | 0.546 | 1.00 | 0.987 | 0.00 | 21.58 |
| s1_camera_motion | no_entity | 0.014 | 74.25 | 0.000 | 0.00 | 556.25 |
| s1_camera_motion | no_relations | 1.000 | 0.00 | 1.000 | 0.00 | 0.00 |
| s1_occlusion | full | 1.000 | 0.00 | 1.000 | 0.00 | 16.00 |
| s1_occlusion | no_memory | 0.608 | 1.00 | 0.989 | 0.00 | 28.88 |
| s1_occlusion | no_entity | 0.011 | 92.00 | 0.000 | 0.00 | 710.00 |
| s1_occlusion | no_relations | 1.000 | 0.00 | 1.000 | 0.00 | 0.00 |
| s4_g1_pick_place | full | 1.000 | 0.00 | 1.000 | 0.00 | 8.36 |
| s4_g1_pick_place | no_memory | 1.000 | 0.00 | 1.000 | 0.00 | 8.36 |
| s4_g1_pick_place | no_entity | 0.066 | 16.91 | 0.000 | 0.00 | 74.32 |
| s4_g1_pick_place | no_relations | 1.000 | 0.00 | 1.000 | 0.00 | 0.00 |

## How to read this

The replay consumes only `obs_detections.parquet`; it never reads GT for
association. GT is used after the fact for scoring. `no_memory` and
`no_entity` are architecture ablations on the same detection stream, so the
difference is the state layer, not perception. `no_relations` should keep
identity intact while `relations_n` drops to zero and `facts_n` stays at
zero unless derived facts are enabled; that is the relation-layer control.
`relations_n` is the cumulative count of distinct state relations at that
frame; ablations that mint fresh IDs (`no_entity`) inflate it by design.
