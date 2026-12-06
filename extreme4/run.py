import sys, json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'isdwr_v27'))
import population_r as p
import numpy as np
from concurrent.futures import ProcessPoolExecutor
SC={'LH':(10.2,1.0),'LL':(10.2,.25),'HH':(17.9,1.0),'HL':(17.9,.25)}
for k,(d,r) in SC.items(): p.SC[k]={'name':k,'team':{'demand_per_work_hour':d},'recovery':r,'lwi':{}}
settings=json.loads((p.ROOT/'candidate_C.json').read_text());settings.update(lab_demand_log_sd=0.,lab_recovery_median=1.,lab_recovery_log_sd=0.)
def job(t):
 k,seed=t
 a,s,d=p.job((k,seed,365,.05,True,settings));np.savez_compressed(ROOT/f'{k}_{seed}.npz',daily=s,drivers=d,summary=json.dumps(a,default=lambda x:x.item()));return k,seed,a['output'],a['experienced']
if __name__=='__main__':
 tasks=[(k,s) for s in range(3000,3010) for k in SC];
 with ProcessPoolExecutor(max_workers=4) as pool:
  for r in pool.map(job,tasks):print(r,flush=True)
