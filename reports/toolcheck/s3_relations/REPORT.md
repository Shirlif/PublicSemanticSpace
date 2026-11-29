# S3 relations replay: full vs no_relations

> bundles: 1 under `bundles\dev\s3_relations_ood`

## Overall

| variant | n | ID retention | switches | reappearance | facts mean | relations mean | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| full | 1 | 1.000 | 0.00 | 1.000 | 0.00 | 170.00 | 2.457 |
| no_memory | 1 | 1.000 | 0.00 | 1.000 | 0.00 | 170.00 | 2.247 |
| no_entity | 1 | 0.020 | 49.00 | 0.000 | 0.00 | 3551.00 | 38.160 |
| no_relations | 1 | 1.000 | 0.00 | 1.000 | 0.00 | 0.00 | 1.483 |

## Valid bundles only

Bundles where the full runtime has a non-empty identity trace
(1 of 1). Zero-retention bundles are excluded
because they carry no identity signal to ablate.

| variant | n | ID retention | switches |
|---|---:|---:|---:|
| full | 1 | 1.000 | 0.00 |
| no_memory | 1 | 1.000 | 0.00 |
| no_entity | 1 | 0.020 | 49.00 |
| no_relations | 1 | 1.000 | 0.00 |

## By bundle group

| group | variant | ID retention | switches | reappearance | facts | relations |
|---|---|---:|---:|---:|---:|---:|
| 66399bd6 | full | 1.000 | 0.00 | 1.000 | 0.00 | 170.00 |
| 66399bd6 | no_memory | 1.000 | 0.00 | 1.000 | 0.00 | 170.00 |
| 66399bd6 | no_entity | 0.020 | 49.00 | 0.000 | 0.00 | 3551.00 |
| 66399bd6 | no_relations | 1.000 | 0.00 | 1.000 | 0.00 | 0.00 |

## How to read this

The replay consumes only `obs_detections.parquet`; it never reads GT for
association. GT is used after the fact for scoring. `no_memory` and
`no_entity` are architecture ablations on the same detection stream, so the
difference is the state layer, not perception. `no_relations` should keep
identity intact while `relations_n` drops to zero and `facts_n` stays at
zero unless derived facts are enabled; that is the relation-layer control.
`relations_n` is the cumulative count of distinct state relations at that
frame; ablations that mint fresh IDs (`no_entity`) inflate it by design.
