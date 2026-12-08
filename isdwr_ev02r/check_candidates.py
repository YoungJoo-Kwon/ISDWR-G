"""Synthetic smoke/response tests, NOT a RELAX validation."""
from pathlib import Path
import json, csv, math
import numpy as np
from simulate import load
from fastdriver import simulate
from stress_response import stress_step
ROOT=Path(__file__).resolve().parent

def main():
    # Constant zero forcing and causal delayed response.
    s,m=stress_step(1.,0.,0.,0.,0.,1.,0.,.1,.25,.2,1.,1.,24.,1.,0.)
    assert abs(s-math.exp(-.35))<1e-12
    s,m=stress_step(0.,0.,1.,0.,0.,0.,0.,.1,.25,.2,1.,0.,24.,1.,0.)
    assert s==0 and m>0
    results=[]
    for name,variant in json.loads((ROOT/'stress_candidates.json').read_text()).items():
        c,m=load(ROOT/'config.json');c['simulation']['days']=28;c['output']['sample_hours']=1;c['lwi']['enabled']=False
        for p in m:p.update(variant)
        rows,g,st=simulate(c,m)
        r=[x for x in rows if 14*24<=x['hour']<28*24 and x['hour']%24==18]
        wd=np.array([x['S'] for x in r if int(x['hour']//24)%7<5]);off=np.array([x['S'] for x in r if int(x['hour']//24)%7>=5]);
        corr=np.corrcoef([x['e'] for x in r],[x['S'] for x in r])[0,1]
        results.append(dict(variant=name,workday_S=wd.mean(),offday_S=off.mean(),difference=wd.mean()-off.mean(),pooled_effort_S_r=corr,output=g[-1]['cumulative'],balance_error=g[-1]['balance_error'],time_violation=st['max_time_violation'],cap_violation=st['max_cap_violation']))
    with (ROOT/'synthetic_check.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=results[0]);w.writeheader();w.writerows(results)
    for r in results:print(r)
if __name__=='__main__':main()
