"""Paired stochastic convergence experiment. Default short smoke; use --days 365 --repeats 100 for annual study."""
import argparse
from pathlib import Path
import numpy as np
from simulate import load,run,write_csv,ROOT

def main():
 p=argparse.ArgumentParser();p.add_argument('--days',type=int,default=14);p.add_argument('--repeats',type=int,default=2);p.add_argument('--out',default='convergence_results');p.add_argument('--hazard-scale',type=float,default=1.0);a=p.parse_args()
 if a.days<1 or a.repeats<1 or a.hazard_scale<0:p.error('invalid arguments')
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True);rows=[]
 for j in range(a.repeats):
  rr=[]
  for dt in [.05,.025]:
   c,m=load(ROOT/'config.json');c['simulation'].update(days=a.days,dt_hours=dt);c['team']['demand_per_work_hour']=17.9;c['seed']+=j;c['lwi']['baseline_day']*=a.hazard_scale
   for x in m:
    for k in ['r_B','rho_BR','r_F_rest','rho_SR']:x[k]*=.25
   r=run(c,m,out/f'seed_{c["seed"]}_dt_{dt}');rr.append(r);rows.append(dict(seed=c['seed'],dt_hours=dt,**r))
  print('seed',c['seed'],'output relative difference',abs(rr[0]['output']-rr[1]['output'])/max(rr[1]['output'],1e-12),'events',rr[0]['lwi_events'],rr[1]['lwi_events'],flush=True)
 write_csv(out/'paired_runs.csv',rows)
if __name__=='__main__':main()
