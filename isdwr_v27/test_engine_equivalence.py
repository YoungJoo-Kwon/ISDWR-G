"""Compare one full annual C+ path to the uninstrumented CAL02 engine."""
import json,numpy as np
from pathlib import Path
from population_reference import job as reference
from population_r import job as instrumented
ROOT=Path(__file__).resolve().parent
if __name__=='__main__':
    cfg=json.loads((ROOT/'candidate_C.json').read_text()); task=('normal_history',2000,365,.05,True,cfg)
    r,s=reference(task); rr,ss,d=instrumented(task)
    ix=np.isin([p['role'] for p in json.loads((ROOT/'config.json').read_text())['members']],['MS','PhD'])
    assert np.array_equal(s,ss[:,ix]); assert r==rr
    assert np.isclose(d[:,:,1].sum(),rr['output'],rtol=1e-10)
    print('PASS exact daily graduate states and all summary metrics, seed 2000')
