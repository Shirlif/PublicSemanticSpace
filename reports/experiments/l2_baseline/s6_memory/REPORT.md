# L2 baseline: s6_memory (5 episodes)

> bundles: 5 under `bundles\dev\s6_memory`

## Overall

| variant | n | ID retention | switches | reappearance | facts mean | relations mean | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| full | 5 | 1.000 | 0.00 | 1.000 | 0.00 | 8.00 | 0.547 |
| no_memory | 5 | 1.000 | 0.00 | 1.000 | 0.00 | 8.00 | 0.550 |
| no_entity | 5 | 0.033 | 29.00 | 0.000 | 0.00 | 124.00 | 1.539 |
| no_relations | 5 | 1.000 | 0.00 | 1.000 | 0.00 | 0.00 | 0.527 |

## Valid bundles only

Bundles where the full runtime has a non-empty identity trace
(5 of 5). Zero-retention bundles are excluded
because they carry no identity signal to ablate.

| variant | n | ID retention | switches |
|---|---:|---:|---:|
| full | 5 | 1.000 | 0.00 |
| no_memory | 5 | 1.000 | 0.00 |
| no_entity | 5 | 0.033 | 29.00 |
| no_relations | 5 | 1.000 | 0.00 |

## By bundle group

| group | variant | ID retention | switches | reappearance | facts | relations |
|---|---|---:|---:|---:|---:|---:|
| ae566231 | full | 1.000 | 0.00 | 1.000 | 0.00 | 8.00 |
| ae566231 | no_memory | 1.000 | 0.00 | 1.000 | 0.00 | 8.00 |
| ae566231 | no_entity | 0.033 | 29.00 | 0.000 | 0.00 | 124.00 |
| ae566231 | no_relations | 1.000 | 0.00 | 1.000 | 0.00 | 0.00 |

## How to read this

The replay consumes only `obs_detections.parquet`; it never reads GT for
association. GT is used after the fact for scoring. `no_memory` and
`no_entity` are architecture ablations on the same detection stream, so the
difference is the state layer, not perception. `no_relations` should keep
identity intact while `relations_n` drops to zero and `facts_n` stays at
zero unless derived facts are enabled; that is the relation-layer control.
`relations_n` is the cumulative count of distinct state relations at that
frame; ablations that mint fresh IDs (`no_entity`) inflate it by design.
