# P2-B1: noisy detection tiers (no_entity omitted)

> bundles: 12 under `bundles\p2_tiers`

## Overall

| variant | n | ID retention | switches | reappearance | facts mean | relations mean | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| full | 12 | 1.000 | 0.00 | 1.000 | 0.00 | 1605.60 | 16.955 |
| no_memory | 12 | 0.726 | 3.88 | 0.818 | 0.00 | 6224.28 | 75.416 |
| no_relations | 12 | 1.000 | 0.00 | 1.000 | 0.00 | 0.00 | 3.115 |

## Valid bundles only

Bundles where the full runtime has a non-empty identity trace
(12 of 12). Zero-retention bundles are excluded
because they carry no identity signal to ablate.

| variant | n | ID retention | switches |
|---|---:|---:|---:|
| full | 12 | 1.000 | 0.00 |
| no_memory | 12 | 0.726 | 3.88 |
| no_relations | 12 | 1.000 | 0.00 |

## By bundle group

| group | variant | ID retention | switches | reappearance | facts | relations |
|---|---|---:|---:|---:|---:|---:|
| high | full | 1.000 | 0.00 | 1.000 | 0.00 | 2416.62 |
| high | no_memory | 0.815 | 4.04 | 0.700 | 0.00 | 8999.81 |
| high | no_relations | 1.000 | 0.00 | 1.000 | 0.00 | 0.00 |
| low | full | 1.000 | 0.00 | 1.000 | 0.00 | 772.69 |
| low | no_memory | 0.636 | 3.08 | 0.937 | 0.00 | 3003.34 |
| low | no_relations | 1.000 | 0.00 | 1.000 | 0.00 | 0.00 |
| mid | full | 1.000 | 0.00 | 1.000 | 0.00 | 1627.50 |
| mid | no_memory | 0.725 | 4.54 | 0.816 | 0.00 | 6669.68 |
| mid | no_relations | 1.000 | 0.00 | 1.000 | 0.00 | 0.00 |

## How to read this

The replay consumes only `obs_detections.parquet`; it never reads GT for
association. GT is used after the fact for scoring. `no_memory` and
`no_entity` are architecture ablations on the same detection stream, so the
difference is the state layer, not perception. `no_relations` should keep
identity intact while `relations_n` drops to zero and `facts_n` stays at
zero unless derived facts are enabled; that is the relation-layer control.
`relations_n` is the cumulative count of distinct state relations at that
frame; ablations that mint fresh IDs (`no_entity`) inflate it by design.
