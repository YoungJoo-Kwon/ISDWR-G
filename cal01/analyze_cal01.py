"""Analyze CAL01 annual populations. Baseline from previous v2.5.1 MC, checked against v2.6."""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
p=argparse.ArgumentParser();p.add_argument('--dir',default='.');p.add_argument('--baseline',default='../mc_results/mc_runs.csv');a=p.parse_args();d=Path(a.dir)
def read(folder):
 files=sorted((d/folder).glob('*.npz'),key=lambda f:int(f.stem)); zs=[np.load(f) for f in files]; return pd.DataFrame([json.loads(z['summary'].item()) for z in zs]),np.stack([z['daily'] for z in zs])
h,states=read('heterogeneous');b=pd.read_csv(a.baseline).query("scenario=='normal_history'").sort_values('seed').reset_index(drop=True);v,_=read('homogeneous');h=h.sort_values('seed').reset_index(drop=True);assert list(h.seed)==list(b.seed)
# fixed model threshold vs survey: daily B at beginning of day, day 61 onward
B=states[:,60:,:,0];h['grad_daily_B_ge1']=(B>=1).mean(axis=(1,2));h['grad_day365_B_ge1']=(B[:,-1]>=1).mean(axis=1);h['grad_mean_B']=B.mean(axis=(1,2));h['grad_episodes']=h.MS_episodes+h.PhD_episodes;h['grad_experienced']=h.MS_burnout+h.PhD_burnout;h['grad_lwi']=h.MS_lwi+h.PhD_lwi;h['processing_rate']=h.output/h.total_requested
assert b.experienced.max()==0;b['grad_daily_B_ge1']=0.;b['grad_day365_B_ge1']=0.;b['grad_experienced']=b.MS_burnout+b.PhD_burnout;b['grad_annual_B_rate']=b.grad_experienced/6;b['grad_episodes']=b.MS_episodes+b.PhD_episodes;b['grad_lwi']=b.MS_lwi+b.PhD_lwi;b['processing_rate']=b.output/b.total_requested
checks=[]
for _,r in v.iterrows():
 z=b[b.seed==r.seed].iloc[0]; checks.append({'seed':int(r.seed),'output_abs_diff':abs(r.output-z.output),'peak_B_abs_diff':abs(r.peak_B-z.peak_B),'episodes_diff':r.episodes-z.episodes,'lwi_events_diff':r.lwi_events-z.lwi_events,'absence_days_diff':r.lwi_person_days-z.lwi_person_days})
pd.DataFrame(checks).to_csv(d/'baseline_recheck.csv',index=False)
cols=['output','total_requested','backlog','processing_rate','experienced','episodes','repeat_members','end_active','peak_B','grad_experienced','grad_annual_B_rate','grad_daily_B_ge1','grad_day365_B_ge1','grad_episodes','burnout_person_days','lwi_members','lwi_events','lwi_person_days','grad_lwi']
s=[]
for name,df in [('homogeneous',b),('heterogeneous',h)]:
 for c in cols:
  x=df[c];s.append(dict(group=name,metric=c,mean=x.mean(),std=x.std(),min=x.min(),p05=x.quantile(.05),median=x.median(),p95=x.quantile(.95),max=x.max()))
pd.DataFrame(s).to_csv(d/'summary.csv',index=False);h.to_csv(d/'heterogeneous_labs.csv',index=False);b.to_csv(d/'homogeneous_labs.csv',index=False);np.save(d/'graduate_daily.npy',states)
dist=pd.DataFrame({'experienced':range(11),'homogeneous':b.experienced.value_counts().reindex(range(11),fill_value=0).values,'heterogeneous':h.experienced.value_counts().reindex(range(11),fill_value=0).values});dist.to_csv(d/'burnout_distribution.csv',index=False)
print(pd.DataFrame(s).pivot(index='metric',columns='group',values='mean').to_string());print('distribution\n',dist.to_string(index=False)); print('grad dist',h.grad_experienced.value_counts().sort_index().to_dict());print('role',[(r,h[r+'_burnout'].sum(),h[r+'_episodes'].sum(),h[r+'_lwi'].sum()) for r in ['UG','MS','PhD','PD']]);print('lab any',sum(h.experienced>0),'grad',sum(h.grad_experienced>0),'repeat',sum(h.repeat_members>0),'lwi',sum(h.lwi_members>0));print('percentiles',h[['output','processing_rate','peak_B','grad_mean_B','lab_demand_factor','lab_recovery_factor']].describe(percentiles=[.05,.5,.95]).to_string());print('corr',h[['lab_demand_factor','lab_recovery_factor','output','experienced','peak_B']].corr(method='spearman').to_string()); print('checks',checks);print('errors',h[['max_balance_error','max_cap_violation','max_time_violation']].max().to_dict());print('baseline events',sum(b.lwi_members>0)); print('severe group examples',h.nlargest(5,'experienced')[['seed','experienced','grad_experienced','output','lab_demand_factor','lab_recovery_factor','peak_B']].to_string(index=False));print('lwi',h[h.lwi_members>0][['seed','experienced','lwi_members','lwi_person_days']].to_string(index=False))
