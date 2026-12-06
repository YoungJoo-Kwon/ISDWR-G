# Reproduction guide

Commands are run from the repository root unless noted. Install root dependencies first. Use a separate working copy to avoid replacing tracked summary files. Existing reports describe the original full archives, which included raw trajectories; this lightweight repository omits them. To reproduce from scratch:

## CAL01 and CAL02

```sh
cd cal01
python run_cal01.py --model ../isdwr_v26 --out . --start 42 --count 100 --workers 4
python run_cal01.py --model ../isdwr_v26 --out . --mode homogeneous --seeds 42 95 106 131 136 --workers 4
python analyze_cal01.py --dir . --baseline baseline_source.csv
python observe.py . --burn-in 60
cd ..
python cal02/run_cal02.py --n 12
python cal02/run_cal02.py --heldout --n 30 --names base B_high G_combined C_high
python cal02/analyze_cal02.py
```

CAL02 baseline paths depend on regenerated CAL01 NPZ files. The archived observation fit is included; regeneration may overwrite it. Retain a copy for exact historical comparisons.

## CAL03

```sh
python cal03/run_cal03.py --labs 100 --workers 4
python cal03/analyze_cal03.py
python cal03/diagnostics.py
```

## CAL03-R and Extreme4

```sh
python isdwr_v27/population_r.py --labs 60 --days 365 --dt .05 --seed 2000 --workers 4 --out cal03r/runs
python isdwr_v27/analyze_r.py cal03r/runs --out cal03r --train 30 --burn-in 60
python extreme4/run.py
python extreme4/analyze.py
```

## Validation and Monte Carlo

`python isdwr_validation/validate.py --model history/v2.4 --out isdwr_validation` reproduces stage 1. See `isdwr_stage2/VALIDATION_STAGE2.md` for stage 2 and `mc_results/MONTE_CARLO_REPORT_v2.5.1.md` for Monte Carlo; original scripts may have environment-specific default paths. Inspect CLI arguments before running. Historical scripts are snapshots and may require adaptation to your OS.

## Verification scope

`python scripts/check_models.py` exercises existing assertion scripts in isolated subprocesses. Full annual engine equivalence is available separately: `cd isdwr_v27` then `python test_engine_equivalence.py`. No new empirical calibration or full annual reproduction is implied by the repository import. Record Python/library versions, seed, configuration, commit hash and output checksums for future experiments.

See [import verification](IMPORT_VALIDATION.md) for the exact checks performed. Raw NPZ/NPY files and most per-day trajectories are excluded; regenerate them before reanalysis. Some historical report links refer to outputs present only in original archives.
