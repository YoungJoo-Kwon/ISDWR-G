# ISDWR-G Lab 10

Python 3 + NumPy + Matplotlib. Run from this directory:

```bash
python -m pip install -r requirements.txt
python simulate.py --config config.json --out results
python analyze.py
```

30 days starting Monday; 09–18 work with 12–13 break, weekends off; 0.1 h Euler step. 2 PhD (Wmax 2.5), 3 MS (1.5), 5 UG (1). Alpha_S is stress sensitivity (lower = more resistant); all other personal parameters and initial states equal. Fully connected symmetric network, no conflict or shocks. Incoming demand 10.5 standard units/work hour (chosen as 72.4% of total theoretical maximum 14.5); sustainable allocation. Initial queue 1 unit/person. Relative queue pressure, transfer threshold, achievement and reward are normalized by Wmax to avoid automatic rank-dependent psychological effects. Existing group interaction functions retained. Roles are hypothetical capacity assumptions, not empirical assessments. No skill-specific tasks, mentoring hierarchy or role dependency. Output rates include effort, availability and interaction costs; monthly mean is cumulative output / scheduled work hours (not calendar hours). Results are uncalibrated, deterministic and not a validated psychological model. Analyze.py assumes the default results directory and sample_hours=dt_hours. Trust sampled hourly. Individual and team CSV sampled every step. Modify JSON to change conditions. The original simulator supports --compare; analyze.py reads the configured single policy.
