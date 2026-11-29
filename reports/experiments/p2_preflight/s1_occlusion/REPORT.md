# P2 preflight: oracle detection completion

> bundles: 1 under `_external\p2_preflight`

## Overall

| variant | n | ID retention | switches | reappearance | facts mean | relations mean | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| full | 1 | 1.000 | 0.00 | 1.000 | 0.00 | 16.00 | 1.248 |
| no_memory | 1 | 0.608 | 1.00 | 0.989 | 0.00 | 28.88 | 1.456 |
| no_entity | 1 | 0.011 | 92.00 | 0.000 | 0.00 | 710.00 | 8.050 |
| no_relations | 1 | 1.000 | 0.00 | 1.000 | 0.00 | 0.00 | 1.140 |

## Valid bundles only

Bundles where the full runtime has a non-empty identity trace
(1 of 1). Zero-retention bundles are excluded
because they carry no identity signal to ablate.

| variant | n | ID retention | switches |
|---|---:|---:|---:|
| full | 1 | 1.000 | 0.00 |
| no_memory | 1 | 0.608 | 1.00 |
| no_entity | 1 | 0.011 | 92.00 |
| no_relations | 1 | 1.000 | 0.00 |

## By bundle group

| group | variant | ID retention | switches | reappearance | facts | relations |
|---|---|---:|---:|---:|---:|---:|
| s1_occlusion_seed0 | full | 1.000 | 0.00 | 1.000 | 0.00 | 16.00 |
| s1_occlusion_seed0 | no_memory | 0.608 | 1.00 | 0.989 | 0.00 | 28.88 |
| s1_occlusion_seed0 | no_entity | 0.011 | 92.00 | 0.000 | 0.00 | 710.00 |
| s1_occlusion_seed0 | no_relations | 1.000 | 0.00 | 1.000 | 0.00 | 0.00 |

## How to read this

The replay consumes only `obs_detections.parquet`; it never reads GT for
association. GT is used after the fact for scoring. `no_memory` and
`no_entity` are architecture ablations on the same detection stream, so the
difference is the state layer, not perception. `no_relations` should keep
identity intact while `relations_n` drops to zero and `facts_n` stays at
zero unless derived facts are enabled; that is the relation-layer control.
`relations_n` is the cumulative count of distinct state relations at that
frame; ablations that mint fresh IDs (`no_entity`) inflate it by design.
