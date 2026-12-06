import sys,json,os,pathlib,argparse
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R=pathlib.Path(__file__).resolve().parent; D=R.parent
sys.path[:0]=[str(D/'cal02'),str(D/'isdwr_v26')]
from population_cal02 import job
variants={'BASE':{},'C+':json.loads((D/'cal02/candidate_C.json').read_text()),'G':json.loads((D/'cal02/candidate_G.json').read_text())}
def run(task):
 v,s=task; p=R/'runs'/v/f'{s}.npz';p.parent.mkdir(parents=True,exist_ok=True)
 if not p.exists():
  r,a=job(('normal_history',s,365,.05,True,variants[v])); np.savez_compressed(p,daily=a,summary=json.dumps(r,default=lambda x:x.item()))
 return v,s
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--labs',type=int,default=100);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
 with ProcessPoolExecutor(max_workers=a.workers) as pool:
  for v,s in pool.map(run,[(v,s) for s in range(1000,1000+a.labs) for v in variants]):print(v,s,flush=True)
