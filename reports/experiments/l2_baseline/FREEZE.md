# L2 baseline v1 — freeze

- frozen: 2026-11-29T15:08:32Z
- git HEAD: `440d6a2293534910638f81221578d018f22464dc` (working tree dirty: True)
- Python: `3.13.7`; platform: `Windows-11-10.0.26200-SP0`
- input manifests: 33; valid bundles: 19
- outputs hashed: 15; code files hashed: 6

## Outputs

| file | sha256 |
|---|---|
| `reports/experiments/l2_baseline/metrics.json` | `1ad6cd2ec1c9f6cf…` |
| `reports/experiments/l2_baseline/REPORT.md` | `30409d4e93a404ce…` |
| `reports/experiments/l2_baseline/baseline.csv` | `43d5743d78b4892b…` |
| `reports/experiments/l2_baseline/bootstrap.json` | `60f88ce24a2dcef5…` |
| `reports/experiments/l2_baseline/s4_task_events.csv` | `dde0975a9c1a2309…` |
| `reports/experiments/l2_baseline/D1_summary.md` | `6ff5dcdc3bb35d0e…` |
| `reports/experiments/l2_baseline/zero_signal_audit.md` | `50982d10f78ae2bd…` |
| `reports/experiments/l2_baseline/s1_occlusion_20/metrics.json` | `0378b9025cb4167a…` |
| `reports/experiments/l2_baseline/s1_occlusion_20/REPORT.md` | `267231474c546e5f…` |
| `reports/experiments/l2_baseline/s6_memory/metrics.json` | `e26249d101a69ddb…` |
| `reports/experiments/l2_baseline/s6_memory/REPORT.md` | `9484eafa320d7c4a…` |
| `reports/experiments/l2_baseline/s3_relations_ood/metrics.json` | `5306884ab9c9cb65…` |
| `reports/experiments/l2_baseline/s3_relations_ood/REPORT.md` | `ea30cc7dcc699adc…` |
| `docs/experiments/PSS-L2-Baseline-Report.md` | `8bf5a542af781552…` |
| `docs/plans/PSS-L2-基线实验计划.md` | `928bc01bbdb3b1b4…` |

## Code

| file | sha256 |
|---|---|
| `pss/detect/replay.py` | `a397961024fcc666…` |
| `pss/detect/session_replay.py` | `5224c6dcccf1e46b…` |
| `pss/isaac/bundle.py` | `6ffb144862f41943…` |
| `pss/eval/scripts/run_gap_l2_memory.py` | `def0ef81e13d2711…` |
| `pss/metrics/cost.py` | `6d67ce6e25070177…` |
| `tests/test_relation_replay.py` | `0dd79b19b3a25968…` |

## 说明

- 这是 **baseline v1**；后续 P2 新数据的结果必须与这份冻结结果对照。
- 工作区含未提交的 replay/关系指标修复；`FREEZE.json` 记录了代码文件哈希，重跑前先核对。
- 输入 bundle 是 `bundles/dev` 的 33 个 `manifest.json`；每个的 sha256 在 `FREEZE.json.inputs`。
- 冻结不改变 `notes/claims.json`；仍是 mechanism-only。
