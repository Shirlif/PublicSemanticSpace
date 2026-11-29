# Task-routing headroom

- results: `eval/results/task_routing/summary.json`
- headroom = 1 - best single; max delta = best fused arm - best single
- the conclusion column is numeric only; channel independence is checked separately by `scripts/check_channel_independence.py`

| task | best single | fixed uniform | fixed logistic | gate | vote | headroom | max delta vs best | conclusion |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| contact | 0.7600 | 0.7626 | 0.7808 | 0.7705 | 0.7626 | 0.2400 | +0.0208 | capability-evidence |
| distance | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | +0.0000 | mechanism-only |
| material | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | +0.0000 | mechanism-only |
| occlusion | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | +0.0000 | mechanism-only |

Summary: capability-evidence (numeric): contact; mechanism-only: distance, material, occlusion (criterion: headroom >= 0.05 and best single < 0.95).
