# Initial import verification

- Recovered source snapshots from original ZIP archives. SHA-256 checksums and origins are recorded in IMPORT_MANIFEST.json.
- Existing v2.6 test_lwi.py and test_improvements.py completed successfully.
- Existing v2.7-R test_burnout_state.py completed successfully. The combined smoke runner timed out during the v2.7-R LWI tests, so the v2.7-R LWI/improvements suite has not been fully rerun for this import.
- Syntax checked all Python files; parsed all JSON files.
- No new annual experiments or independent empirical validation performed. CI configuration is provided but has not run on GitHub.
- Local check environment: Python 3.13.5, NumPy 2.3.5, pandas 2.2.3, Numba 0.65.1. Dependency ranges are proposed, not a fully pinned reproducibility lockfile.
- CAL01 entrypoint main guard added for multiprocessing compatibility; Windows end-to-end execution not tested. Historical source files are preserved as snapshots, not claimed to be fully runnable.
- Basic credential-pattern scan found no matching tokens or private keys. This is not a comprehensive public-disclosure audit.
