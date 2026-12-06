"""CAL03-R diagnostic slow states, daily causal update; not clinical scales.
Input snapshots at 00:00; drivers are integrated over that calendar day.
I/C at day t use drivers only through day t-1. No feedback to production.
"""
import numpy as np
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parent
DEFAULT=json.loads((ROOT/'burnout_config.json').read_text()) if (ROOT/'burnout_config.json').exists() else {}

def slow_states(drivers, cfg=None):
    cfg={**DEFAULT,**(cfg or {})}
    d=np.asarray(drivers,float)
    if d.ndim<3 or d.shape[-1]!=7 or not np.isfinite(d).all(): raise ValueError('drivers shape/finite')
    # shape (..., day, member, 7)
    I=np.full(d.shape[:-3]+(d.shape[-2],),cfg['initial']); C=I.copy()
    out=np.empty(d.shape[:-1]+(2,)); ai=-np.expm1(-np.log(2)/cfg['I_half_days']); ac=-np.expm1(-np.log(2)/cfg['C_half_days'])
    ri=-np.expm1(-np.log(2)/(cfg['I_half_days']*cfg['rest_half_multiplier'])); rc=-np.expm1(-np.log(2)/(cfg['C_half_days']*cfg['rest_half_multiplier']))
    weights=np.asarray(cfg['C_weights'],float); assert np.isclose(weights.sum(),1) and (weights>=0).all()
    for t in range(d.shape[-3]):
        out[...,t,:,0]=I; out[...,t,:,1]=C
        assigned,done,h,b,s,u,absence=np.moveaxis(d[...,t,:,:],-1,0)
        exp=np.clip(h/cfg['reference_work_hours'],0,1)
        # No evidence of goal failure if no assigned work. Old queued work can make done>assigned.
        gap=np.clip(1-done/np.maximum(assigned,1e-12),0,1)
        target=np.clip((weights[0]*b+weights[1]*s+weights[2]*u)/np.maximum(h,1e-12),0,1)
        # Entirely absent: no occupational input and no inferred clinical recovery.
        rest=np.clip(1-exp,0,1)*np.clip(1-absence/24,0,1)
        I=np.clip(I+ai*exp*(assigned>1e-9)*(gap-I)+ri*rest*(cfg['rest_baseline']-I),0,1)
        C=np.clip(C+ac*exp*(target-C)+rc*rest*(cfg['rest_baseline']-C),0,1)
    return out

def trailing(a,w):
    cs=np.concatenate([np.zeros_like(a[...,:1,:,:]),np.cumsum(a,axis=-3)],axis=-3)
    idx=np.arange(a.shape[-3])+1; start=np.maximum(idx-w,0)
    return (np.take(cs,idx,axis=-3)-np.take(cs,start,axis=-3))/np.minimum(idx,w).reshape((-1,1,1))

def score_variants(states, drivers, cfg=None):
    from observe import scores
    old=scores(states); slow=slow_states(drivers,cfg)
    smooth=trailing(old,14)
    r1=old.copy();r1[...,1:3]=smooth[...,1:3]
    r2=old.copy();r2[...,1]=slow[...,0]
    r3=old.copy();r3[...,2]=slow[...,1]
    r4=r2.copy();r4[...,2]=slow[...,1]
    return {'R0':old,'R1':r1,'R2':r2,'R3':r3,'R4':r4}
