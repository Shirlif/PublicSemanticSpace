# S4-PSS 9-variant ablation (dev)

- episodes: 27  seeds per variant: [3]
- spec hashes: sha256:ff57707c68bd731ee77801d067fca334ca48b9b75ca2c262df7539669de838cc
- oracle GT boxes/poses (no GT ids); success = GT cup in bin AND all skills ok.

| variant | n | success | 95% CI (Wilson) | delta vs full | delta 95% CI | steps |
|---|---|---|---|---|---|---|
| full | 3 | 1.000 | [0.438, 1.000] | - | - | 284 |
| no_entity | 3 | 1.000 | [0.438, 1.000] | +0.000 | [+0.000, +0.000] | 284 |
| no_relations | 3 | 0.000 | [0.000, 0.562] | -1.000 | [-1.000, -1.000] | 244 |
| no_memory | 3 | 1.000 | [0.438, 1.000] | +0.000 | [+0.000, +0.000] | 284 |
| no_active_set | 3 | 1.000 | [0.438, 1.000] | +0.000 | [+0.000, +0.000] | 284 |
| no_uncertainty | 3 | 1.000 | [0.438, 1.000] | +0.000 | [+0.000, +0.000] | 284 |
| no_audit | 3 | 1.000 | [0.438, 1.000] | +0.000 | [+0.000, +0.000] | 284 |
| flat_context | 3 | 0.000 | [0.000, 0.562] | -1.000 | [-1.000, -1.000] | 244 |
| no_tools | 3 | 1.000 | [0.438, 1.000] | +0.000 | [+0.000, +0.000] | 284 |

Bundles: `bundles/dev/s4_pss_pick_place/<hash8>/<variant>/seed<k>/`.
Per-episode reports: `scorecards/s4_pss_ablation/<variant>_seed<k>.json`.
dev caveat: 3 seeds, not the official 9 x 50 x 3; deltas are preliminary.
