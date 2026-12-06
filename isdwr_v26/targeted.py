from mc_fast import *
from screen import hits,names
import pandas as pd
if __name__=='__main__':
 tasks=[]
 for name in names:
  for seed in range(42,142):
   if hits(name,seed)[0] and not (OUT/'fast_runs'/f'{name}_{seed}.csv').exists():tasks.append((name,seed))
 # complete each seed's related scenarios in order; ensure reference runs for missing names
 for name in names+['normal_off','stress_off']:
  if not (OUT/'fast_runs'/f'{name}_42.csv').exists():tasks.insert(0,(name,42))
 print('tasks',len(tasks),flush=True)
 with ProcessPoolExecutor(max_workers=4) as pool:list(pool.map(job,tasks))
