# s1_hard_reid_gate scorecard

- device_class: `dev`
- detector_tier: `frozen_real`
- episodes: 5  seeds: [0, 1, 2, 3, 4]
- spec hashes: `sha256:37f0c8b8b823b56aaaa8a4dc1a0c1873934f925c4e56e2158c7ed5f6e7ca286f`

| metric | mean | std | 95% CI | min | max |
|---|---|---|---|---|---|
| idf1 | 0.6324 | 0.0928 | ±0.0813 | 0.5405 | 0.7694 |
| id_retention | 0.7529 | 0.0975 | ±0.0854 | 0.6423 | 0.8916 |
| id_switches | 0.8833 | 0.4065 | ±0.3564 | 0.3333 | 1.4167 |
| duplicate_rate | 0.6465 | 0.2481 | ±0.2175 | 0.3077 | 0.9375 |
| reappearance_rate | 0.4215 | 0.2113 | ±0.1852 | 0.2308 | 0.7692 |
| slot_purity | 0.8696 | 0.0517 | ±0.0453 | 0.8098 | 0.9278 |
| twin_ambiguity_rate | 0.0000 | 0.0000 | ±0.0000 | 0.0000 | 0.0000 |
| twin_mean_max_similarity | 0.6895 | 0.0621 | ±0.0545 | 0.6214 | 0.7620 |

## bundles

- seed 0: `bundles\dev\s1_hard_reid_gate\37f0c8b8\seed0`
- seed 1: `bundles\dev\s1_hard_reid_gate\37f0c8b8\seed1`
- seed 2: `bundles\dev\s1_hard_reid_gate\37f0c8b8\seed2`
- seed 3: `bundles\dev\s1_hard_reid_gate\37f0c8b8\seed3`
- seed 4: `bundles\dev\s1_hard_reid_gate\37f0c8b8\seed4`

