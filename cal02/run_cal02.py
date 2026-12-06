import sys,json,argparse,pathlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
ROOT=pathlib.Path(__file__).resolve().parent; MODEL=ROOT.parent/'isdwr_v26'; BASE=ROOT.parent/'cal01'
sys.path.insert(0,str(MODEL))
from population_cal02 import job
from observe import assess,KEYS
fit=json.loads((BASE/'observation_fit.json').read_text()); cut=np.array([fit['thresholds'][k] for k in KEYS]); targets=fit['targets']
variants={'base':{},'A_low':{'lab_recovery_median':.65},'A_high':{'lab_recovery_median':.85},'B_low':{'lab_recovery_log_sd':.15},'B_high':{'lab_recovery_log_sd':.45},'C_low':{'B_half_log_sd':.2,'F_recovery_log_sd':.1},'C_high':{'B_half_log_sd':.65,'F_recovery_log_sd':.4},'D_low':{'external_stress_median_per_hour':.0075},'D_high':{'external_stress_median_per_hour':.03},'E_short':{'B_half_days':7},'E_long':{'B_half_days':30},'F_equal':{'lab_recovery_median':1.0},'G_combined':{'lab_recovery_median':.8,'lab_recovery_log_sd':.4,'B_half_days':16}}
def task_run(task):
 name,seed=task; out=ROOT/'runs'/name/f'{seed}.json';out.parent.mkdir(parents=True,exist_ok=True)
 if out.exists(): return name,seed
 if name=='base':
  with np.load(BASE/'heterogeneous'/f'{seed}.npz') as z:r=json.loads(z['summary'].item());a=z['daily']
 else:r,a=job(('normal_history',seed,365,.05,True,variants[name]))
 r.update(assess(a[60:],cut));r['grad_daily_B_ge1']=float((a[60:,:,0]>=1).mean());r['grad_annual_rate']=(r['MS_burnout']+r['PhD_burnout'])/6;r['grad_episodes']=r['MS_episodes']+r['PhD_episodes'];r['processing_rate']=r['output']/r['total_requested'];r['variant']=name
 out.write_text(json.dumps(r,default=lambda x:x.item()));return name,seed
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);p.add_argument('--n',type=int,default=12);p.add_argument('--names',nargs='+',default=list(variants));p.add_argument('--heldout',action='store_true');a=p.parse_args();rng=np.random.default_rng(20261205);seeds=sorted(rng.choice(np.arange(112,142) if a.heldout else np.arange(42,112),a.n,replace=False).tolist());print('seeds',seeds,flush=True);tasks=[(v,s) for s in seeds for v in a.names];(ROOT/'experiment_design.json').write_text(json.dumps({'variants':variants,'baseline':json.loads((MODEL/'population_config.json').read_text()),'thresholds':fit['thresholds'],'targets':targets,'days':365,'dt':.05,'burn_in':60,'seed_sampling':20261205},indent=2));
 with ProcessPoolExecutor(max_workers=a.workers) as pool:
  for v,s in pool.map(task_run,tasks):print(v,s,flush=True)
