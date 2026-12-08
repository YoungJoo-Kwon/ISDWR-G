"""State integration, episode tracking and conservation checks."""
import numpy as np
from fast import advance, PARAMS,GROUP
from lwi import LWI

def mentor_weights(M,avail):
    present=(avail>0).astype(float)
    weighted=M*present[:,None]*present[None,:]*avail[:,None]
    return weighted/np.maximum(weighted.sum(axis=0),1e-12)[None,:]

def simulate(c,members):
    s=c['simulation'];g=c['team'];n=len(members);ids=[p['id'] for p in members];roles=[p['role'] for p in members];keys='x e S F B A Q V Y m P'.split();X=np.array([[p['initial'].get(k,0) for p in members] for k in keys],float);X=np.vstack((X,np.zeros(n)));pv=np.array([[p[k] for p in members] for k in PARAMS]);gv=np.array([g[k] for k in GROUP]);C=np.array(c['networks']['contact'],float);Cn=C/np.maximum(C.sum(axis=1,keepdims=True),1e-12);K=np.array(c['networks']['conflict'],float);T=np.full((n,n),c['networks']['trust_initial']);np.fill_diagonal(T,0)
    mentor=c['mentoring'];budgets=np.array([min(mentor['fraction']*mentor['role_multiplier'][r],mentor['role_cap'][r]) for r in roles]);beta=np.array([mentor['max_gain'][r] for r in roles]);skill=np.array([mentor['skill'][r] for r in roles]);M=np.zeros((n,n))
    if not 0<=mentor['fraction']<=1 or mentor['half_saturation']<=0 or np.any(budgets<0) or np.any(budgets>1) or np.any(beta<0) or np.any(skill<0):raise ValueError('Invalid mentoring parameters')
    for giver,receivers in mentor['links'].items():
        if giver in receivers or len(set(receivers))!=len(receivers):raise ValueError('Invalid mentoring links')
        for receiver in receivers:M[ids.index(receiver),ids.index(giver)]=1/len(receivers)
    wl=c['workload'];load=np.array([wl['role_weights'][r] for r in roles],float);ug=np.array([r=='UG' for r in roles]);ms=np.array([r=='MS' for r in roles]);protect=wl['protect_undergraduates'];limit=wl['ug_max_relative_to_ms'];learning=np.array([wl['learning_fraction_of_idle'][r] for r in roles]);learn_effort=wl['learning_effort']
    if np.any(load<=0) or np.any((learning<0)|(learning>1)) or not 0<=learn_effort<=1 or not 0<=limit<=1 or (protect and ug.any() and not ms.any()):raise ValueError('Invalid workload settings')
    dt=s['dt_hours'];steps=round(s['days']*24/dt);policy=['equal','performance','sustainable'].index(g['allocation']);peak=np.zeros(n);active=np.zeros(n,bool);prev=np.zeros(n,bool);ep=np.zeros(n,int);raw=np.zeros(n,int);starts=np.full(n,np.nan);events=[];rows=[];groups=[];work_steps=0;exposure=0;mentor_hours=np.zeros(n);assigned=np.zeros(n);incoming=np.zeros(n);trans=np.zeros(n);research=np.zeros(n);learn=np.zeros(n);rest=np.zeros(n);episode_hours=np.zeros(n);demand=0.;initial=X[6].sum()+X[10].sum();base_avail=np.array([p['availability'] for p in members]);threshold=c['output']['episode_threshold'];rearm=c['output']['episode_rearm'];sample=max(1,round(c['output'].get('sample_hours',24)/dt));max_violation=0.
    if not 0<=rearm<threshold:raise ValueError('Require 0 <= rearm < threshold')
    lwi=LWI(c.get("lwi",{}),n,c.get("seed",42)); pending=0.; total_requested=0.; max_time_violation=0.
    from schedule import daily_factors
    factors,rec,closed=daily_factors(c)
    for step in range(steps+1):
        t=round(step*dt,10);day=int(t//24);hour=t%24;work=float(day%7 not in s['weekend'] and s['work_start']<=hour<s['work_end'] and not s['break_start']<=hour<s['break_end']);work*=float(not closed[min(day,len(closed)-1)]);B=X[4];peak=np.maximum(peak,B);above=B>=threshold;raw+=above&~prev;prev=above.copy()
        for i in np.flatnonzero(active&(B<=rearm)):
            events.append(dict(member=ids[i],start_hour=starts[i],end_hour=t,duration_hours=t-starts[i],status='recovered'));active[i]=False
        start=above&~active;ep+=start;active[start]=True;starts[start]=t
        capacity=lwi.update(t,dt if step<steps else 0,B,X[2],active,start,work,ids,X[3])
        if step%sample==0 or step==steps:
            rows.extend(dict(member=ids[i],hour=t,**{k:float(X[j,i]) for j,k in enumerate(keys)},episodes=int(ep[i]),active_episode=int(active[i]),Z=int(lwi.z[i]),H=float(lwi.H[i]),N_memory=float(lwi.N[i]),capacity=float(capacity[i])) for i in range(n));groups.append(dict(hour=t,cumulative=X[10].sum(),queue=X[6].sum()+pending,unassigned=pending,lwi_active=int((lwi.z==3).sum()),mean_B=B.mean(),max_B=B.max(),active_episodes=int(active.sum()),episodes=int(ep.sum()),balance_error=initial+total_requested-X[10].sum()-X[6].sum()-pending))
        if step==steps:break
        if work:work_steps+=1;exposure+=above.sum()
        episode_hours+=dt*active
        avail=base_avail.copy();ext=np.zeros(n)
        for event in c.get('events',[]):
            if event['start_hour']<=t<event['end_hour']:
                i=ids.index(event['member']);ext[i]+=event.get('stress_add',0);avail[i]*=event.get('availability_multiplier',1)
        avail=np.clip(avail*capacity,0,1)
        # Exclude unavailable members from work interactions; keep original trust matrix.
        present=(avail>0).astype(float); mask=present[:,None]*present[None,:]
        Cwork=C*mask; Cnorm=Cwork/np.maximum(Cwork.sum(axis=1,keepdims=True),1e-12); Mwork=mentor_weights(M,avail)
        daily_demand=gv[1]*factors[day]; requested=daily_demand*work*dt; total_requested+=requested; pending+=requested
        localgv=gv.copy(); localgv[1]=min(pending/dt,daily_demand+c.get("lwi",{}).get("backlog_release_per_hour",0.0)) if work else 0.
        localpv=pv.copy(); localpv[[32,33,37,39],:]*=rec[day]
        w,d,mo,_,_,_,_,_,ho,tr,rt,lt,rr,inc,co=advance(X,T,Cwork,Cnorm,K*mask,Mwork,budgets,beta,skill,mentor['half_saturation'],localpv,localgv,policy,work,avail,ext,dt,load,ug,ms,limit,protect,learning,learn_effort)
        max_time_violation=max(max_time_violation,float(np.max(rt+lt+mo+ho+co-work*avail)))
        if max_time_violation>1e-9:raise RuntimeError("Activity capacity violated")
        pending=max(0.,pending-dt*d.sum()); demand+=dt*d.sum();mentor_hours+=dt*mo;assigned+=dt*d;incoming+=dt*inc;trans+=dt*tr;research+=dt*rt;learn+=dt*lt;rest+=dt*rr
        if protect and ug.any():max_violation=max(max_violation,float(np.max((d+inc)[ug])-limit*np.mean((d+inc)[ms])))
        if max_violation>1e-9:raise RuntimeError('UG workload cap violated')
        if not np.isfinite(X).all() or abs(initial+demand-X[10].sum()-X[6].sum())>1e-6*max(1,demand):raise RuntimeError('Nonfinite state or balance failure')
        if abs(initial+total_requested-X[10].sum()-X[6].sum()-pending)>1e-6*max(1,total_requested):raise RuntimeError('Total queue balance failure')
        if np.any(w< -1e-10) or np.any(w>pv[6]+1e-10):raise RuntimeError('Rate outside bounds')
    for i in np.flatnonzero(active):events.append(dict(member=ids[i],start_hour=starts[i],end_hour=t,duration_hours=t-starts[i],status='ongoing_at_end'))
    lwi.finish(t,ids)
    return rows,groups,dict(lwi=lwi,peak=peak,episodes=ep,raw=raw,events=events,work_steps=work_steps,exposure=exposure,mentor_hours=mentor_hours,assigned=assigned,incoming=incoming,transfer=trans,research_hours=research,learning_hours=learn,rest_hours=rest,episode_hours=episode_hours,active_episode=active,max_cap_violation=max_violation,max_time_violation=max_time_violation,total_requested=total_requested)
