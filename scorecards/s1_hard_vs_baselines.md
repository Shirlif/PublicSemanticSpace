# s1_hard vs baselines

- episodes: 5  detector_tier: frozen_real

| method | IDF1 | retention | switches | duplicate | reappearance |
|---|---|---|---|---|---|
| full | 0.5652 | 0.6858 | 1.17 | 1.0321 | 0.2543 |
| no_entity | 0.0236 | 0.0288 | 34.37 | 0.9717 | 0.0000 |
| B1_text | 0.4941 | 0.5901 | 1.18 | 0.5408 | 0.0529 |
| B2_sort | 0.4920 | 0.5879 | 1.23 | 0.6129 | 0.0949 |

## full − baseline (paired bootstrap, 95% CI)

- no_entity / idf1: +0.5416 [+0.5148, +0.5684]
- no_entity / id_retention: +0.6571 [+0.6299, +0.6845]
- no_entity / reappearance_rate: +0.2543 [+0.2000, +0.3014]
- B1_text / idf1: +0.0711 [+0.0418, +0.1003]
- B1_text / id_retention: +0.0958 [+0.0657, +0.1259]
- B1_text / reappearance_rate: +0.2014 [+0.1423, +0.2629]
- B2_sort / idf1: +0.0732 [+0.0385, +0.1079]
- B2_sort / id_retention: +0.0979 [+0.0617, +0.1341]
- B2_sort / reappearance_rate: +0.1594 [+0.1019, +0.2363]
