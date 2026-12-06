"""CAL01: paired seeds; run from arbitrary cwd with --model pointing to v2.6."""
import argparse, sys, os, json, pathlib
from concurrent.futures import ProcessPoolExecutor

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',default='../isdwr_v26');p.add_argument('--out',default='.');p.add_argument('--start',type=int,default=42);p.add_argument('--count',type=int,default=100);p.add_argument('--workers',type=int,default=4);p.add_argument('--mode',choices=['heterogeneous','homogeneous'],default='heterogeneous');p.add_argument('--seeds',type=int,nargs='+');a=p.parse_args();sys.path.insert(0,str(pathlib.Path(a.model).resolve()))
    from population import job
    import numpy as np
    out=pathlib.Path(a.out)/a.mode;out.mkdir(parents=True,exist_ok=True)
    seeds=a.seeds or list(range(a.start,a.start+a.count));tasks=[('normal_history',s,365,.05,a.mode=='heterogeneous') for s in seeds if not (out/f'{s}.npz').exists()]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
     for result,states in pool.map(job,tasks):
      s=result['seed'];np.savez_compressed(out/f'{s}.npz',daily=states,summary=np.array(json.dumps(result,default=lambda o:o.item())))
      print(s,round(result['output'],2),result['experienced'],round(float(result['peak_B']),3),flush=True)

if __name__ == "__main__":
    main()
