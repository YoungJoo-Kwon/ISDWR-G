"""Hypothetical functional incapacity, not a clinical prediction. Time in hours."""
import numpy as np
class LWI:
    def __init__(self,c,n,seed):
        self.c=c; self.enabled=c.get('enabled',False); self.rng=np.random.default_rng(seed)
        self.H=np.zeros(n); self.N=np.zeros(n); self.z=np.zeros(n,int); self.until=np.zeros(n); self.start=np.zeros(n); self.count=np.zeros(n,int); self.hours=np.zeros(n); self.lost=np.zeros(n); self.events=[]; self.peak=0; self.ready=np.zeros(n,int)
        if self.enabled:
            days=c.get('return_ready_days',3)
            if not np.isfinite(days) or days<1 or int(days)!=days: raise ValueError('return_ready_days')
            for k,default in [('return_B_max',.8),('return_S_max',.5),('return_F_max',.5)]:
                if not np.isfinite(c.get(k,default)) or c.get(k,default)<0: raise ValueError(k)
            for k in ['history_days','recurrence_days','leave_median_days','return_days','hazard_cap_day','severe_B']:
                if not np.isfinite(c[k]) or c[k]<=0: raise ValueError(k)
            for k in ['baseline_day','beta_B','beta_H','beta_N','beta_S','leave_log_sigma']:
                if not np.isfinite(c[k]) or c[k]<0: raise ValueError(k)
            for k in ['severe_capacity','return_initial']:
                if not 0<=c[k]<=1: raise ValueError(k)
    def update(self,t,dt,B,S,active,new,work,ids,F=None):
        if not self.enabled: return np.ones(len(B))
        c=self.c; self.N+=new
        # Functional readiness proxy, not clinical clearance.
        daily=dt>0 and abs(t%24)<1e-8
        if daily:
            eligible=(self.z==3)&(t>=self.until)
            good=(B<=c.get('return_B_max',.8))&(S<=c.get('return_S_max',.5))
            if F is not None: good &= F<=c.get('return_F_max',.5)
            self.ready=np.where(eligible&good,self.ready+1,0)
        for i in np.flatnonzero((self.z==3)&(self.ready>=c.get('return_ready_days',3))):
            self.events.append(dict(member=ids[i],start_hour=self.start[i],end_hour=t,duration_hours=t-self.start[i],status='return_started'))
            self.z[i]=4;self.start[i]=t;self.until[i]=t+24*c['return_days']
        self.z[(self.z==4)&(t>=self.until)]=0
        ordinary=self.z<3; self.z[ordinary]=np.where(active[ordinary],np.where(B[ordinary]>=c['severe_B'],2,1),0)
        # Daily decisions, with a bounded daily hazard. No dt-dependent random draws.
        if daily:
            risk=c['beta_B']*np.maximum(B-1,0)+c['beta_H']*self.H+c['beta_N']*self.N+c['beta_S']*S
            hazard=np.minimum(c['hazard_cap_day'],c['baseline_day']*np.exp(np.clip(risk,0,50)))
            draw=self.rng.random(len(B)); durations=self.rng.lognormal(np.log(c['leave_median_days']),c['leave_log_sigma'],size=len(B))
            hit=(draw < -np.expm1(-hazard))&(self.z!=3)
            for i in np.flatnonzero(hit):
                self.z[i]=3; self.start[i]=t; self.until[i]=t+24*durations[i];self.count[i]+=1;self.ready[i]=0
        cap=np.ones(len(B));cap[self.z==2]=c['severe_capacity'];cap[self.z==3]=0
        ix=self.z==4;cap[ix]=c['return_initial']+(1-c['return_initial'])*np.clip((t-self.start[ix])/(24*c['return_days']),0,1)
        self.hours+=dt*(self.z==3);self.lost+=dt*work*(1-cap);self.peak=max(self.peak,int((self.z==3).sum()))
        # Exponentially weighted mean excess severity (dimensionless).
        a=-np.expm1(-np.log(2)*dt/(24*c['history_days'])); self.H+=(np.maximum(B-1,0)-self.H)*a
        self.N*=np.exp(-np.log(2)*dt/(24*c['recurrence_days']))
        return cap
    def finish(self,t,ids):
        for i in np.flatnonzero(self.z==3):self.events.append(dict(member=ids[i],start_hour=self.start[i],end_hour=t,duration_hours=t-self.start[i],status='ongoing_at_end'))
