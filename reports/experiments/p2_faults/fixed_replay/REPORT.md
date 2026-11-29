# S4 fixed runner: 11 faults

> bundles: 11 under `bundles\p2_s4_fixed\s4_g1_pick_place`

## Overall

| variant | n | ID retention | switches | reappearance | facts mean | relations mean | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| full | 11 | 1.000 | 0.00 | 1.000 | 0.00 | 7.91 | 0.553 |
| no_memory | 11 | 1.000 | 0.00 | 1.000 | 0.00 | 7.91 | 0.427 |
| no_entity | 11 | 0.065 | 18.36 | 0.000 | 0.00 | 75.32 | 1.040 |
| no_relations | 11 | 1.000 | 0.00 | 1.000 | 0.00 | 0.00 | 0.365 |

## Valid bundles only

Bundles where the full runtime has a non-empty identity trace
(11 of 11). Zero-retention bundles are excluded
because they carry no identity signal to ablate.

| variant | n | ID retention | switches |
|---|---:|---:|---:|
| full | 11 | 1.000 | 0.00 |
| no_memory | 11 | 1.000 | 0.00 |
| no_entity | 11 | 0.065 | 18.36 |
| no_relations | 11 | 1.000 | 0.00 |

## By bundle group

| group | variant | ID retention | switches | reappearance | facts | relations |
|---|---|---:|---:|---:|---:|---:|
| fbfcc066 | full | 1.000 | 0.00 | 1.000 | 0.00 | 7.91 |
| fbfcc066 | no_memory | 1.000 | 0.00 | 1.000 | 0.00 | 7.91 |
| fbfcc066 | no_entity | 0.065 | 18.36 | 0.000 | 0.00 | 75.32 |
| fbfcc066 | no_relations | 1.000 | 0.00 | 1.000 | 0.00 | 0.00 |

## How to read this

The replay consumes only `obs_detections.parquet`; it never reads GT for
association. GT is used after the fact for scoring. `no_memory` and
`no_entity` are architecture ablations on the same detection stream, so the
difference is the state layer, not perception. `no_relations` should keep
identity intact while `relations_n` drops to zero and `facts_n` stays at
zero unless derived facts are enabled; that is the relation-layer control.
`relations_n` is the cumulative count of distinct state relations at that
frame; ablations that mint fresh IDs (`no_entity`) inflate it by design.
