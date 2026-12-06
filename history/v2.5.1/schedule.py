import numpy as np

def daily_factors(c):
    s=c['simulation']; p=c.get('schedule',{}); n=int(s['days']); d=np.arange(n); work=~np.isin(d%7,s['weekend']); f=np.ones(n); r=np.ones(n); closed=np.zeros(n,bool)
    for b in p.get('blocks',[]):
        period=int(b['period_days']); start=int(b.get('start_day',0)); duration=int(b['duration_days'])
        if not 0<=start<period or not 0<duration<=period: raise ValueError('Invalid schedule block')
        mask=((d-start)%period)<duration
        for key,a in [('demand_factor',f),('recovery_factor',r)]:
            val=float(b.get(key,1));
            if not np.isfinite(val) or val<0: raise ValueError(key)
            a[mask]*=val
        if b.get('closed',False):closed|=mask
    if p.get('preserve_total_demand',False):
        denom=f[work&~closed].sum()
        if denom<=0:raise ValueError('No open demand days')
        f*=work.sum()/denom
    return f,r,closed
