# P2-C2: s6_memory_occlusion 5 seeds

> bundles: 5 under `bundles\p2_sim\dev\s6_memory_occlusion`

## Overall

| variant | n | ID retention | switches | reappearance | facts mean | relations mean | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| full | 5 | 1.000 | 0.00 | 1.000 | 0.00 | 12.00 | 0.653 |
| no_memory | 5 | 0.894 | 0.33 | 0.987 | 0.00 | 13.87 | 0.641 |
| no_relations | 5 | 1.000 | 0.00 | 1.000 | 0.00 | 0.00 | 0.493 |

## Valid bundles only

Bundles where the full runtime has a non-empty identity trace
(5 of 5). Zero-retention bundles are excluded
because they carry no identity signal to ablate.

| variant | n | ID retention | switches |
|---|---:|---:|---:|
| full | 5 | 1.000 | 0.00 |
| no_memory | 5 | 0.894 | 0.33 |
| no_relations | 5 | 1.000 | 0.00 |

## By bundle group

| group | variant | ID retention | switches | reappearance | facts | relations |
|---|---|---:|---:|---:|---:|---:|
| 6be2fde6 | full | 1.000 | 0.00 | 1.000 | 0.00 | 12.00 |
| 6be2fde6 | no_memory | 0.894 | 0.33 | 0.987 | 0.00 | 13.87 |
| 6be2fde6 | no_relations | 1.000 | 0.00 | 1.000 | 0.00 | 0.00 |

## How to read this

The replay consumes only `obs_detections.parquet`; it never reads GT for
association. GT is used after the fact for scoring. `no_memory` and
`no_entity` are architecture ablations on the same detection stream, so the
difference is the state layer, not perception. `no_relations` should keep
identity intact while `relations_n` drops to zero and `facts_n` stays at
zero unless derived facts are enabled; that is the relation-layer control.
`relations_n` is the cumulative count of distinct state relations at that
frame; ablations that mint fresh IDs (`no_entity`) inflate it by design.
