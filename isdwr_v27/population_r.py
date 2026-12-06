"""v2.6 population driver; original v2.5.1 advance kernel with heterogeneous inputs."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np, json, csv
from numba import njit
from fast import advance, PARAMS,GROUP
from simulate import load,write_csv
from schedule import daily_factors
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parent; OUT=ROOT.parent/'mc_results'; SC={s['name']:s for s in json.loads((ROOT/'scenarios.json').read_text())}
@njit(cache=True)
def core(X,pv,gv,C,K,T,M,budgets,beta,skill,km,load,ug,ms,limit,protect,learning,le,base,dt,days,workmask,factors,rec,closed,policy,threshold,rearm,lp,draw,durations,external):
 n=X.shape[1]; daily_states=np.zeros((days,n,5)); drivers=np.zeros((days,n,7)); peak=np.zeros(n); active=np.zeros(n,np.bool_); ep=np.zeros(n,np.int64); H=np.zeros(n); N=np.zeros(n); z=np.zeros(n,np.int64); until=np.zeros(n); start=np.zeros(n); ready=np.zeros(n,np.int64); counts=np.zeros(n,np.int64); hours=np.zeros(n); lost=np.zeros(n); ehrs=np.zeros(n); pending=0.;total=0.; maxconc=0; init=X[6].sum()+X[10].sum(); maxbal=0.; maxcap=0.; maxtime=0.;work_steps=0; exposure=0; mentoring=0.; ext=np.zeros(n); spd=round(24/dt); steps=days*spd; enabled=lp[0]>0
 for step in range(steps+1):
  t=round(step*dt,10);day=step//spd;work=0.
  if day<days and not closed[day]:work=workmask[day%7,step%spd]
  B=X[4]; S=X[2];F=X[3];peak=np.maximum(peak,B); above=B>=threshold
  for i in range(n):
   if active[i] and B[i]<=rearm:active[i]=False
   if above[i] and not active[i]:active[i]=True;ep[i]+=1;N[i]+=1
  cap=np.ones(n)
  if enabled:
   daily=step<steps and step%spd==0
   for i in range(n):
    if daily:
     if z[i]==3 and t>=until[i] and B[i]<=lp[13] and S[i]<=lp[14] and F[i]<=lp[15]:ready[i]+=1
     else:ready[i]=0
    if z[i]==3 and ready[i]>=lp[16]:z[i]=4;start[i]=t;until[i]=t+24*lp[9]
    if z[i]==4 and t>=until[i]:z[i]=0
    if z[i]<3:z[i]=2 if active[i] and B[i]>=lp[10] else (1 if active[i] else 0)
    if daily:
     risk=lp[4]*max(B[i]-1,0)+lp[5]*H[i]+lp[6]*N[i]+lp[7]*S[i]
     hz=min(lp[2],lp[1]*np.exp(min(max(risk,0.),50.)))
     if z[i]!=3 and draw[day,i]<-np.expm1(-hz):z[i]=3;start[i]=t;until[i]=t+24*durations[day,i];counts[i]+=1;ready[i]=0
    if z[i]==2:cap[i]=lp[11]
    elif z[i]==3:cap[i]=0.
    elif z[i]==4:cap[i]=lp[12]+(1-lp[12])*min(1.,max(0.,(t-start[i])/(24*lp[9])))
   maxconc=max(maxconc,np.sum(z==3))
  if step==steps:break
  if step%spd==0:
   daily_states[day,:,0]=B;daily_states[day,:,1]=S;daily_states[day,:,2]=F;daily_states[day,:,3]=X[0];daily_states[day,:,4]=X[5]
  ext=external[day]
  if enabled:
   hours+=dt*(z==3);lost+=dt*work*(1-cap)
   H+=(np.maximum(B-1,0)-H)*(-np.expm1(-np.log(2)*dt/(24*lp[3])))
   N*=np.exp(-np.log(2)*dt/(24*lp[8]))
  if work>0:work_steps+=1;exposure+=np.sum(above)
  ehrs+=dt*active
  avail=np.minimum(1.,np.maximum(0.,base*cap));present=(avail>0).astype(np.float64);mask=present.reshape(n,1)*present.reshape(1,n);cw=C*mask;cn=cw/np.maximum(cw.sum(axis=1),1e-12).reshape(n,1);mw=M*mask*avail.reshape(n,1);mw=mw/np.maximum(mw.sum(axis=0),1e-12).reshape(1,n)
  dd=gv[1]*factors[day];requested=dd*work*dt;total+=requested;pending+=requested;lg=gv.copy();lg[1]=min(pending/dt,dd+lp[17]) if work>0 else 0.;pp=pv.copy()
  for idx in (32,33,37,39):pp[idx,:]*=rec[day]
  w,d,mo,_,_,_,_,_,ho,tr,rt,lt,rr,inc,co=advance(X,T,cw,cn,K*mask,mw,budgets,beta,skill,km,pp,lg,policy,work,avail,ext,dt,load,ug,ms,limit,protect,learning,le)
  # Diagnostic-only daily accumulators: no feedback to existing engine.
  if work>0:
   weight=dt*work*avail
   ratio=(X[8]+1e-6)/(X[7]+1e-6)
   peer=cn@ratio
   unfair=np.where(cw.sum(axis=1)>0,np.maximum(0.,peer-ratio)/np.maximum(peer,1e-6),0.)
   drivers[day,:,0]+=dt*np.maximum(d+tr,0.)
   drivers[day,:,1]+=dt*w
   drivers[day,:,2]+=weight
   drivers[day,:,3]+=weight*X[4]/(1.+X[4])
   drivers[day,:,4]+=weight*X[2]/(pv[5]+X[2])
   drivers[day,:,5]+=weight*np.minimum(1.,unfair)
  drivers[day,:,6]+=dt*(z==3)
  pending=max(0.,pending-dt*d.sum());mentoring+=dt*mo.sum();maxtime=max(maxtime,np.max(rt+lt+mo+ho+co-work*avail));maxbal=max(maxbal,abs(init+total-X[10].sum()-X[6].sum()-pending))
  if protect: maxcap=max(maxcap,np.max((d+inc)[ug])-limit*np.mean((d+inc)[ms]))
  if maxtime>1e-9 or maxcap>1e-9 or maxbal>1e-6*max(1.,total) or not np.isfinite(X).all():raise ValueError('constraint')
 return X[10].copy(),ep,peak,active,counts,hours,lost,z,maxconc,total,X[6].sum()+pending,maxbal,maxcap,maxtime,work_steps,exposure,ehrs,mentoring,daily_states,drivers

def job(task):
 name,seed,days,dt,hetero,overrides=task;s=SC[name];c,m=load(ROOT/'config.json');c['team'].update(s.get('team',{}));c['lwi'].update(s.get('lwi',{}));c['seed']=seed;c['schedule']=s.get('schedule',{});g=c['team'];sim=c['simulation'];sim['days']=days;sim['dt_hours']=dt;n=len(m);roles=[p['role'] for p in m];ids=[p['id'] for p in m];assert not c.get('events')
 for p in m:
  for k in ['r_B','rho_BR','r_F_rest','rho_SR']:p[k]*=s.get('recovery',1)
 settings=json.loads((ROOT/'population_config.json').read_text());settings.update(overrides); rngp=np.random.default_rng(np.random.SeedSequence([seed,260])); external=np.zeros((days,n))
 lab_demand=1.;lab_recovery=1.
 if hetero:
  lab_demand=float(np.clip(rngp.lognormal(0,settings['lab_demand_log_sd']),.65,1.4));lab_recovery=float(np.clip(rngp.lognormal(np.log(settings['lab_recovery_median']),settings['lab_recovery_log_sd']),.25,1.5));g['demand_per_work_hour']*=lab_demand
  for p in m:
   p['alpha_S']*=float(np.clip(rngp.lognormal(0,settings['sensitivity_log_sd']),.5,2));half=float(np.clip(rngp.lognormal(np.log(settings['B_half_days']),settings['B_half_log_sd']),3,90));p['r_B']*=14/half;p['rho_BR']*=14/half
   p['r_F_rest']*=float(np.clip(rngp.lognormal(0,settings['F_recovery_log_sd']),.4,2));p['initial']['B']=float(rngp.uniform(.02,.4))
   for k in ['r_B','rho_BR','r_F_rest','rho_SR']:p[k]*=lab_recovery
  chronic=rngp.lognormal(np.log(settings['external_stress_median_per_hour']),settings['external_stress_log_sd'],n);noise=np.zeros(n)
  for day in range(days):
   noise=.85*noise+np.sqrt(1-.85**2)*rngp.normal(0,.35,n);external[day]=chronic*np.exp(noise)
 X=np.array([[p['initial'].get(k,0) for p in m] for k in 'x e S F B A Q V Y m P'.split()],float);pv=np.array([[p[k] for p in m] for k in PARAMS]);gv=np.array([g[k] for k in GROUP]);C=np.array(c['networks']['contact'],float);K=np.array(c['networks']['conflict'],float);T=np.full((n,n),c['networks']['trust_initial']);np.fill_diagonal(T,0);me=c['mentoring'];budgets=np.array([min(me['fraction']*me['role_multiplier'][r],me['role_cap'][r]) for r in roles]);beta=np.array([me['max_gain'][r] for r in roles]);skill=np.array([me['skill'][r] for r in roles]);M=np.zeros((n,n))
 for giver,receivers in me['links'].items():
  for receiver in receivers:M[ids.index(receiver),ids.index(giver)]=1/len(receivers)
 wl=c['workload'];ld=np.array([wl['role_weights'][r] for r in roles],float);ug=np.array([r=='UG' for r in roles]);ms=np.array([r=='MS' for r in roles]);learning=np.array([wl['learning_fraction_of_idle'][r] for r in roles]);base=np.array([p['availability'] for p in m]);f,r,closed=daily_factors(c);hours=np.round(np.arange(round(24/dt))*dt,10);wm=np.array([(d not in sim['weekend'])*(hours>=sim['work_start'])*(hours<sim['work_end'])*~((hours>=sim['break_start'])&(hours<sim['break_end'])) for d in range(7)],float);l=c['lwi'];lp=np.array([l[k] for k in ['enabled','baseline_day','hazard_cap_day','history_days','beta_B','beta_H','beta_N','beta_S','recurrence_days','return_days','severe_B','severe_capacity','return_initial','return_B_max','return_S_max','return_F_max','return_ready_days','backlog_release_per_hour']],float);rng=np.random.default_rng(seed);draw=np.empty((days,n));dur=np.empty_like(draw)
 for d in range(days):draw[d]=rng.random(n);dur[d]=rng.lognormal(np.log(l['leave_median_days']),l['leave_log_sigma'],size=n)
 P,ep,peak,active,counts,absence,lost,z,mc,total,queue,bal,cv,tv,ws,exposure,ehrs,mentoring,states,drivers=core(X,pv,gv,C,K,T,M,budgets,beta,skill,me['half_saturation'],ld,ug,ms,wl['ug_max_relative_to_ms'],wl['protect_undergraduates'],learning,wl['learning_effort'],base,dt,days,wm,f,r,closed,['equal','performance','sustainable'].index(g['allocation']),c['output']['episode_threshold'],c['output']['episode_rearm'],lp,draw,dur,external)
 result=dict(scenario=name,seed=seed,output=P.sum(),backlog=queue,total_requested=total,experienced=int((ep>0).sum()),episodes=int(ep.sum()),repeat_members=int((ep>1).sum()),end_active=int(active.sum()),peak_B=peak.max(),exposure_pct=100*exposure/max(1,n*ws),burnout_person_days=ehrs.sum()/24,lwi_members=int((counts>0).sum()),lwi_events=int(counts.sum()),lwi_repeat=int((counts>1).sum()),lwi_end=int((z==3).sum()),lwi_person_days=absence.sum()/24,lwi_lost_work_hours=lost.sum(),lwi_peak_concurrent=mc,max_balance_error=bal,max_cap_violation=cv,max_time_violation=tv,mentor_hours=mentoring)
 for role in ['UG','MS','PhD','PD']:
  ix=np.array([v==role for v in roles]);result.update({role+'_output':P[ix].sum(),role+'_burnout':int((ep[ix]>0).sum()),role+'_episodes':int(ep[ix].sum()),role+'_lwi':int((counts[ix]>0).sum())})
 result.update(lab_demand_factor=lab_demand,lab_recovery_factor=lab_recovery,grad_annual_B_rate=float((ep[ms|np.array([r=='PhD' for r in roles])]>0).mean()))
 return result,states,drivers

if __name__=='__main__':
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--labs',type=int,default=60);ap.add_argument('--days',type=int,default=365);ap.add_argument('--dt',type=float,default=.05);ap.add_argument('--seed',type=int,default=2000);ap.add_argument('--workers',type=int,default=4);ap.add_argument('--out',default='cal03r_runs');ap.add_argument('--candidate',choices=['BASE','C','G'],default='C');a=ap.parse_args();dest=Path(a.out);dest.mkdir(parents=True,exist_ok=True)
 settings={} if a.candidate=='BASE' else json.loads((ROOT/f'candidate_{a.candidate}.json').read_text())
 tasks=[('normal_history',a.seed+i,a.days,a.dt,True,settings) for i in range(a.labs)]
 def save(r):
  summary,states,drivers=r; np.savez_compressed(dest/f"{summary['seed']}.npz",daily=states,drivers=drivers,summary=json.dumps(summary,default=lambda x:x.item()));print(summary['seed'],flush=True)
 save(job(tasks[0]))
 with ProcessPoolExecutor(max_workers=a.workers) as pool:
  for r in pool.map(job,tasks[1:]):save(r)
