# S5-PSS fault recovery (dev, base_fixed)

- main variant: `full`  episodes: 30  spec hashes: sha256:ff57707c68bd731ee77801d067fca334ca48b9b75ca2c262df7539669de838cc
- PSS in the loop; recovery = goal still reached after injection.
- `base_disturb` / `path_blocked` are event-only on `base_fixed` (ADR-001).

| fault | n | recovery | 95% CI (Wilson) | attempts |
|---|---|---|---|---|
| occlusion_insert | 3 | 1.000 | [0.438, 1.000] | 1.0 |
| object_relocate | 3 | 1.000 | [0.438, 1.000] | 1.0 |
| object_remove | 3 | 0.000 | [0.000, 0.562] | 3.0 |
| grasp_slip | 3 | 1.000 | [0.438, 1.000] | 2.0 |
| camera_dropout | 3 | 1.000 | [0.438, 1.000] | 1.0 |
| lighting_shock | 3 | 1.000 | [0.438, 1.000] | 1.0 |
| twin_swap | 3 | 1.000 | [0.438, 1.000] | 1.0 |
| joint_limit | 3 | 0.667 | [0.208, 0.939] | 2.3 |
| base_disturb | 3 | 1.000 | [0.438, 1.000] | 1.0 |
| path_blocked | 3 | 1.000 | [0.438, 1.000] | 1.0 |

Bundles: `bundles/dev/s4_pss_pick_place/<hash8>/<variant>/<fault>/seed<k>/`.
Per-episode reports: `scorecards/s5_pss/<fault>_<variant>_seed<k>.json`.
dev caveat: 3 seeds per fault; official 3 seeds x 20 episodes per fault.
