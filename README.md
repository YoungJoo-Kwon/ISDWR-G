# ISDWR-G

Research prototype for individual psychological resource dynamics, work productivity, burnout and recovery in research groups.

**Reference model:** v2.6. **Experimental extension:** v2.7-R (proposed tag `v2.7.0-alpha.1`). Neither is clinically or empirically validated. Do not use for diagnosis, treatment decisions or personnel evaluation. Synthetic outcomes are not real-world prevalence estimates.

## Layout

| Directory | Contents |
|---|---|
| `isdwr_v26/` | reference engine, configurations, observation functions and tests |
| `isdwr_v27/` | experimental slow I/C states, original and instrumented engines |
| `cal01/`–`cal03/`, `cal03r/` | calibration and structural experiments |
| `extreme4/` | four extreme workload/recovery scenarios |
| `mc251/`, `mc_results/` | Monte Carlo engine and aggregate outputs |
| `isdwr_validation/`, `isdwr_stage2/` | prior numerical validation |
| `history/` | historical source snapshots, not reconstructed Git commits |
| `docs/` | model designs and reproducibility guide |

The original sibling-directory layout is intentionally retained to preserve relative imports and configurations. Large trajectory files are omitted. See [reproduction guide](docs/REPRODUCIBILITY.md) before running the experiments.

## Quick start

Python 3.11 or 3.12 recommended. From the repository root:

```sh
python -m pip install -r requirements.txt
python scripts/check_models.py
```

```sh
cd isdwr_v26
python population.py --labs 2 --days 7 --workers 1 --out population_results
```

See [baseline documentation](isdwr_v26/README.md) (legacy heading retained) and [experimental documentation](isdwr_v27/README.md). For model versions and known limitations see [CHANGELOG](CHANGELOG.md), [ROADMAP](ROADMAP.md) and [design](docs/ISDWR-G_MODEL_DESIGN_v2.7-R.md).

No license has been selected. Public visibility alone does not grant a software reuse license. Survey references are recorded in `isdwr_v26/targets.json`.
