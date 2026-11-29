# P2-C1: s1_occlusion_20 10 seeds (no_entity omitted)

> bundles: 10 under `bundles\p2_sim\dev\s1_occlusion_20`

## Overall

| variant | n | ID retention | switches | reappearance | facts mean | relations mean | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| full | 10 | 1.000 | 0.00 | 1.000 | 0.00 | 719.40 | 7.978 |
| no_memory | 10 | 0.602 | 1.39 | 0.984 | 0.00 | 1597.88 | 17.697 |
| no_relations | 10 | 1.000 | 0.00 | 1.000 | 0.00 | 0.00 | 3.078 |

## Valid bundles only

Bundles where the full runtime has a non-empty identity trace
(10 of 10). Zero-retention bundles are excluded
because they carry no identity signal to ablate.

| variant | n | ID retention | switches |
|---|---:|---:|---:|
| full | 10 | 1.000 | 0.00 |
| no_memory | 10 | 0.602 | 1.39 |
| no_relations | 10 | 1.000 | 0.00 |

## By bundle group

| group | variant | ID retention | switches | reappearance | facts | relations |
|---|---|---:|---:|---:|---:|---:|
| 18c18c5e | full | 1.000 | 0.00 | 1.000 | 0.00 | 719.40 |
| 18c18c5e | no_memory | 0.602 | 1.39 | 0.984 | 0.00 | 1597.88 |
| 18c18c5e | no_relations | 1.000 | 0.00 | 1.000 | 0.00 | 0.00 |

## How to read this

The replay consumes only `obs_detections.parquet`; it never reads GT for
association. GT is used after the fact for scoring. `no_memory` and
`no_entity` are architecture ablations on the same detection stream, so the
difference is the state layer, not perception. `no_relations` should keep
identity intact while `relations_n` drops to zero and `facts_n` stays at
zero unless derived facts are enabled; that is the relation-layer control.
`relations_n` is the cumulative count of distinct state relations at that
frame; ablations that mint fresh IDs (`no_entity`) inflate it by design.
