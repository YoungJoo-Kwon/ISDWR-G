"""Exact no-event trajectory reuse for common-random-number ensembles.
For a no-event reference trajectory, daily hazard can be reconstructed from the
sampled post-LWI-update H and N. Until first event, every path is identical.
If no daily uniform is below the reference hazard, path reuse is exact.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,pandas as pd,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent; OUT=ROOT.parent/'mc_results';SC={s['name']:s for s in json.loads((ROOT/'scenarios.json').read_text())}; cfg=json.loads((ROOT/'config.json').read_text()); dt=cfg['simulation']['dt_hours']; names=['normal_history','cycle_deadline','cycle_overload','cycle_leave','stress_history','stress_current','stress_fast','stress_slow']
def hits(name,seed):
 l=cfg['lwi']|SC[name].get('lwi',{}); df=pd.read_csv(OUT/name/'42'/'individual_daily.csv');df=df[df.hour<8760];B=df.B.values.reshape(-1,10);S=df.S.values.reshape(-1,10);I=np.maximum(B-1,0);a=-np.expm1(-np.log(2)*dt/(24*l['history_days']));H=(df.H.values.reshape(-1,10)-a*I)/(1-a);N=df.N_memory.values.reshape(-1,10)/np.exp(-np.log(2)*dt/(24*l['recurrence_days']));risk=l['beta_B']*I+l['beta_H']*H+l['beta_N']*N+l['beta_S']*S;hz=np.minimum(l['hazard_cap_day'],l['baseline_day']*np.exp(np.clip(risk,0,50)));p=-np.expm1(-hz);rng=np.random.default_rng(seed);draw=np.empty_like(p)
 for d in range(len(p)):draw[d]=rng.random(10);rng.lognormal(np.log(l['leave_median_days']),l['leave_log_sigma'],size=10)
 return bool(np.any(draw<p+1e-13)),float(p.sum())
if __name__=='__main__':
 for name in names:
  r=[s for s in range(42,142) if hits(name,s)[0]]; print(name,len(r),r,'sum hazard probability',hits(name,42)[1],flush=True)
