import sys, math, csv, argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
ROOT=Path(__file__).resolve().parent

def job(task):
 model,out,env,half,dt,days=task
 sys.path.insert(0,str(model))
 from simulate import load,run
 c,m=load(model/'config.json'); c['simulation'].update(days=days,dt_hours=dt)
 demand,rec={'normal':(13.4,1),'stress':(17.9,.25)}[env];c['team']['demand_per_work_hour']=demand
 for p in m:
  scale=(math.log(2)/(24*half))/(p['r_B']+p['rho_BR']) if half else 1
  for k in ['r_B','rho_BR']:p[k]*=scale*rec
  for k in ['r_F_rest','rho_SR']:p[k]*=rec
 name=f'{env}_h{half}_dt{dt}_d{days}'
 s=run(c,m,out/name)
 return dict(name=name,environment=env,half_days=half or math.log(2)/(.012*24),dt=dt,days=days,**s)

def main():
 a=argparse.ArgumentParser();a.add_argument('--model',type=Path,default=ROOT/'model');a.add_argument('--out',type=Path,default=ROOT/'results');a.add_argument('--workers',type=int,default=4);a.add_argument('--days',type=int,default=365);a.add_argument('--quick',action='store_true');a.add_argument('--subset',choices=['all','normal','stress','convergence'],default='all');a.add_argument('--halves',type=float,nargs='+',default=[0,7,14,30]);a.add_argument('--dt',type=float,default=.05);a=a.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 tasks=[(a.model.resolve(),a.out.resolve(),env,h,a.dt,a.days) for h in a.halves for env in ['normal','stress'] if a.subset in ['all',env]]
 if a.subset in ['all','convergence'] and not a.quick: tasks += [(a.model.resolve(),a.out.resolve(),'stress',h,.025,a.days) for h in [0,14]]
 with (a.out/'summary.csv').open('w',newline='') as f,ProcessPoolExecutor(max_workers=a.workers) as pool:
  writer=None
  for future in as_completed([pool.submit(job,t) for t in tasks]):
   r=future.result()
   if writer is None:writer=csv.DictWriter(f,fieldnames=list(r));writer.writeheader()
   writer.writerow(r);f.flush();print(r,flush=True)
if __name__=='__main__':main()
