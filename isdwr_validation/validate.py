import argparse,csv,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

def execute(task):
 root,name,days,dt,demand,rec,param,factor,special=task
 sys.path.insert(0,str(root));from simulate import load
 from fastdriver import simulate
 c,m=load(root/'config.json');c['simulation'].update(days=days,dt_hours=dt);c['team']['demand_per_work_hour']=demand
 for p in m:
  for k in ['r_B','rho_BR','r_F_rest','rho_SR']:p[k]*=rec
  if param in p:p[param]*=factor
 if param in c['team']:c['team'][param]*=factor
 if param=='mentoring':c['mentoring']['fraction']*=factor
 if special=='empty':
  for p in m:p['initial']['Q']=0
 if special=='rest':c['simulation']['weekend']=list(range(7));c['team']['demand_per_work_hour']=0
 if special=='unavailable':
  for p in m:p['availability']=0
 rows,g,s=simulate(c,m);last=g[-1];ep=s['episodes'];end=rows[-len(m):]
 return dict(name=name,days=days,dt=dt,demand=demand,recovery=rec,parameter=param,factor=factor,output=last['cumulative'],queue=last['queue'],peak_B=max(s['peak']),mean_end_B=np.mean([r['B'] for r in end]),experienced=int(sum(ep>0)),episodes=int(sum(ep)),max_balance=max(abs(r['balance_error']) for r in g),cap_violation=s['max_cap_violation'],min_S=min(r['S'] for r in rows),min_F=min(r['F'] for r in rows),min_Q=min(r['Q'] for r in rows),end_S=np.mean([r['S'] for r in end]),end_F=np.mean([r['F'] for r in end]),mentor_hours=sum(s['mentor_hours']),learning_hours=sum(s['learning_hours']),work_hours=s['work_steps']*dt,assigned=sum(s['assigned']),ug_ms_ratio=np.mean(s['assigned'][:2])/max(1e-15,np.mean(s['assigned'][2:5])))

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--model',type=Path,default=Path(__file__).resolve().parent.parent/'isdwr_v24');ap.add_argument('--out',type=Path,default=Path(__file__).resolve().parent);ap.add_argument('--workers',type=int,default=4);a=ap.parse_args();root=a.model.resolve();a.out.mkdir(exist_ok=True,parents=True);tasks=[]
 def add(name,days=30,dt=.1,demand=13.4,rec=1,param='',factor=1,special=''):tasks.append((root,name,days,dt,demand,rec,param,factor,special))
 for label,d,r in [('normal',13.4,1),('stress',17.9,.25)]:
  for dt in [.25,.1,.05,.025]:add(f'conv_{label}_{dt}',dt=dt,demand=d,rec=r)
 for label,d,r in [('normal',13.4,1),('stress',17.9,.25)]:
  for p in ['alpha_S','r_F_rest','r_B','stress_gap','stress_queue','mentoring','support_strength']:
   for f in [.75,1.25]:add(f'sens_{label}_{p}_{f}',days=14,demand=d,rec=r,param=p,factor=f)
  add(f'sens_{label}_base',days=14,demand=d,rec=r)
 add('zero_demand_empty',days=2,demand=0,special='empty');add('zero_demand_backlog',days=2,demand=0);add('rest_only',days=2,demand=0,special='rest');add('all_unavailable',days=2,special='unavailable');add('no_mentoring',days=2,param='mentoring',factor=0)
 print('warmup',flush=True);execute((root,'warmup',1,.1,13.4,1,'',1,''));print('running',len(tasks),flush=True)
 with (a.out/'validation_results.csv').open('w',newline='') as f:
  writer=None
  with ProcessPoolExecutor(max_workers=a.workers) as pool:
   for result in pool.map(execute,tasks):
    if writer is None:writer=csv.DictWriter(f,fieldnames=list(result));writer.writeheader()
    writer.writerow(result);f.flush();print(result['name'],round(result['output'],3),round(result['peak_B'],4),flush=True)
if __name__=='__main__':main()
