# Relation correctness

> bundles: 5 under `bundles\p2_sim_v2\dev\s3_relations_ood_lhs`

## Overall

| bundle | TP | FP | FN | precision | recall | F1 | macro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bundles/p2_sim_v2/dev/s3_relations_ood_lhs/9818fc6f/seed0` | 8700 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.000 |
| `bundles/p2_sim_v2/dev/s3_relations_ood_lhs/9818fc6f/seed1` | 8700 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.000 |
| `bundles/p2_sim_v2/dev/s3_relations_ood_lhs/9818fc6f/seed2` | 8100 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.000 |
| `bundles/p2_sim_v2/dev/s3_relations_ood_lhs/9818fc6f/seed3` | 8500 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.000 |
| `bundles/p2_sim_v2/dev/s3_relations_ood_lhs/9818fc6f/seed4` | 8200 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.000 |

## By predicate

| bundle | predicate | support | precision | recall | F1 | low support |
|---|---|---:|---:|---:|---:|---|
| `bundles/p2_sim_v2/dev/s3_relations_ood_lhs/9818fc6f/seed0` | `behind` | 2150 | 1.000 | 1.000 | 1.000 | False |
| `bundles/p2_sim_v2/dev/s3_relations_ood_lhs/9818fc6f/seed0` | `in_front_of` | 2150 | 1.000 | 1.000 | 1.000 | False |
| `bundles/p2_sim_v2/dev/s3_relations_ood_lhs/9818fc6f/seed0` | `left_of` | 2150 | 1.000 | 1.000 | 1.000 | False |
| `bundles/p2_sim_v2/dev/s3_relations_ood_lhs/9818fc6f/seed0` | `near` | 100 | 1.000 | 1.000 | 1.000 | False |
| `bundles/p2_sim_v2/dev/s3_relations_ood_lhs/9818fc6f/seed0` | `right_of` | 2150 | 1.000 | 1.000 | 1.000 | False |
| `bundles/p2_sim_v2/dev/s3_relations_ood_lhs/9818fc6f/seed1` | `behind` | 2200 | 1.000 | 1.000 | 1.000 | False |
| `bundles/p2_sim_v2/dev/s3_relations_ood_lhs/9818fc6f/seed1` | `in_front_of` | 2200 | 1.000 | 1.000 | 1.000 | False |
| `bundles/p2_sim_v2/dev/s3_relations_ood_lhs/9818fc6f/seed1` | `left_of` | 2150 | 1.000 | 1.000 | 1.000 | False |
| `bundles/p2_sim_v2/dev/s3_relations_ood_lhs/9818fc6f/seed1` | `right_of` | 2150 | 1.000 | 1.000 | 1.000 | False |
| `bundles/p2_sim_v2/dev/s3_relations_ood_lhs/9818fc6f/seed2` | `behind` | 1950 | 1.000 | 1.000 | 1.000 | False |
| `bundles/p2_sim_v2/dev/s3_relations_ood_lhs/9818fc6f/seed2` | `in_front_of` | 1950 | 1.000 | 1.000 | 1.000 | False |
| `bundles/p2_sim_v2/dev/s3_relations_ood_lhs/9818fc6f/seed2` | `left_of` | 2100 | 1.000 | 1.000 | 1.000 | False |
| `bundles/p2_sim_v2/dev/s3_relations_ood_lhs/9818fc6f/seed2` | `right_of` | 2100 | 1.000 | 1.000 | 1.000 | False |
| `bundles/p2_sim_v2/dev/s3_relations_ood_lhs/9818fc6f/seed3` | `behind` | 2100 | 1.000 | 1.000 | 1.000 | False |
| `bundles/p2_sim_v2/dev/s3_relations_ood_lhs/9818fc6f/seed3` | `in_front_of` | 2100 | 1.000 | 1.000 | 1.000 | False |
| `bundles/p2_sim_v2/dev/s3_relations_ood_lhs/9818fc6f/seed3` | `left_of` | 2150 | 1.000 | 1.000 | 1.000 | False |
| `bundles/p2_sim_v2/dev/s3_relations_ood_lhs/9818fc6f/seed3` | `right_of` | 2150 | 1.000 | 1.000 | 1.000 | False |
| `bundles/p2_sim_v2/dev/s3_relations_ood_lhs/9818fc6f/seed4` | `behind` | 2100 | 1.000 | 1.000 | 1.000 | False |
| `bundles/p2_sim_v2/dev/s3_relations_ood_lhs/9818fc6f/seed4` | `in_front_of` | 2100 | 1.000 | 1.000 | 1.000 | False |
| `bundles/p2_sim_v2/dev/s3_relations_ood_lhs/9818fc6f/seed4` | `left_of` | 2000 | 1.000 | 1.000 | 1.000 | False |
| `bundles/p2_sim_v2/dev/s3_relations_ood_lhs/9818fc6f/seed4` | `right_of` | 2000 | 1.000 | 1.000 | 1.000 | False |

## How to read

- `pred_relations` uses track ids; they are mapped to GT ids through `entity_trace` at the same step.
- Steps are aligned by simulation time: each detection step maps to the closest GT physics step.
- `macro_f1` ignores predicates with support below `--min-support` (default 20).
- A missing track id stays as its own id and counts as a false positive.
