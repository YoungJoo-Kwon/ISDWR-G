import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
from simulate import load,run
ROOT=Path(__file__).resolve().parent
OUT=ROOT.parent/'mc_results'
SC={s['name']:s for s in json.loads((ROOT/'scenarios.json').read_text())}
def job(task):
 name,seed=task;s=SC[name];c,m=load(ROOT/'config.json');c['team'].update(s.get('team',{}));c['lwi'].update(s.get('lwi',{}));c['seed']=seed;c['schedule']=s.get('schedule',{});
 for p in m:
  for k in ['r_B','rho_BR','r_F_rest','rho_SR']:p[k]*=s.get('recovery',1)
 dest=OUT/name/str(seed);r=run(c,m,dest);print(name,seed,r['output'],r['experienced'],r['lwi_members'],flush=True);return name,seed
if __name__=='__main__':
 names=['normal_history','cycle_deadline','cycle_overload','cycle_leave','stress_history','stress_current','stress_fast','stress_slow','stress_off','normal_off']; tasks=[(n,s) for s in range(42,52) for n in names if s==42 or not n.endswith('_off')];
 with ProcessPoolExecutor(max_workers=4) as pool:list(pool.map(job,tasks))
