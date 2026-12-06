import numpy as np
from fast import advance, PARAMS,GROUP

def simulate(c,members):
 s=c['simulation'];g=c['team'];n=len(members);ids=[p['id'] for p in members];keys='x e S F B A Q V Y m P'.split();X=np.array([[p['initial'].get(k,0) for p in members] for k in keys],float);pv=np.array([[p[k] for p in members] for k in PARAMS]);gv=np.array([g[k] for k in GROUP]);C=np.array(c['networks']['contact'],float);Cn=C/np.maximum(C.sum(axis=1,keepdims=True),1e-12);K=np.array(c['networks']['conflict'],float);T=np.full((n,n),c['networks']['trust_initial']);np.fill_diagonal(T,0);mentor=c['mentoring'];budgets=np.array([mentor['fraction']*mentor['role_multiplier'][p['role']] for p in members]);beta=np.array([mentor['max_gain'][p['role']] for p in members]);skill=np.array([mentor['skill'][p['role']] for p in members]);M=np.zeros((n,n));
 for giver,receivers in mentor['links'].items():
  for receiver in receivers:M[ids.index(receiver),ids.index(giver)]=1/len(receivers)
 dt=s['dt_hours'];steps=round(s['days']*24/dt);policy=['equal','performance','sustainable'].index(g['allocation']);peak=np.zeros(n);armed=np.ones(n,bool);prev=np.zeros(n,bool);ep=np.zeros(n,int);raw=np.zeros(n,int);events=[];rows=[];groups=[];work_steps=0;exposure=0;mentor_hours=np.zeros(n);demand=0.;initial=X[6].sum(); avail=np.array([p['availability'] for p in members]); ext=np.zeros(n); threshold=c['output']['episode_threshold'];rearm=c['output']['episode_rearm'];sample=round(24/dt)
 for step in range(steps+1):
  t=round(step*dt,10);day=int(t//24);hour=t%24;work=float(day%7 not in s['weekend'] and s['work_start']<=hour<s['work_end'] and not s['break_start']<=hour<s['break_end']);B=X[4];peak=np.maximum(peak,B);above=B>=threshold;raw+=above&~prev;prev=above.copy();armed|=B<=rearm;start=above&armed;ep+=start;armed[start]=False
  for i in np.flatnonzero(start):events.append(dict(member=ids[i],hour=t,B=B[i]))
  if step%sample==0 or step==steps:
   rows.extend(dict(member=ids[i],B=B[i],P=X[10,i]) for i in range(n));groups.append(dict(hour=t,cumulative=X[10].sum(),queue=X[6].sum(),mean_B=B.mean(),max_B=B.max(),balance_error=initial+demand-X[10].sum()-X[6].sum()))
  if step==steps:break
  if work:work_steps+=1;exposure+=above.sum()
  w,d,mo,*_=advance(X,T,C,Cn,K,M,budgets,beta,skill,mentor['half_saturation'],pv,gv,policy,work,avail,ext,dt);demand+=dt*d.sum();mentor_hours+=dt*mo
  if abs(initial+demand-X[10].sum()-X[6].sum())>1e-6*max(1,demand):raise RuntimeError('balance')
 return rows,groups,dict(peak=peak,episodes=ep,raw=raw,events=events,work_steps=work_steps,exposure=exposure,mentor_hours=mentor_hours)
