"""Build 100-seed ensembles, using proven no-event reference trajectories for screened seeds."""
from screen import hits,names,OUT
import pandas as pd,numpy as np,json
from pathlib import Path
from scipy.stats import binomtest
rows=[]
for name in names:
 ref=pd.read_csv(OUT/'fast_runs'/f'{name}_42.csv').iloc[0].to_dict(); assert ref['lwi_events']==0
 for seed in range(42,142):
  p=OUT/'fast_runs'/f'{name}_{seed}.csv'; hit=hits(name,seed)[0]
  if p.exists():r=pd.read_csv(p).iloc[0].to_dict(); assert bool(r['lwi_events'])==hit,(name,seed,hit,r['lwi_events']);mode='integrated'
  else:
   assert not hit,(name,seed);r=ref.copy();r['seed']=seed;mode='identical_no_event_path'
  r['execution']=mode;rows.append(r)
for name in ['normal_off','stress_off']:
 r=pd.read_csv(OUT/'fast_runs'/f'{name}_42.csv').iloc[0].to_dict();r['execution']='deterministic';rows.append(r)
df=pd.DataFrame(rows);df.to_csv(OUT/'mc_runs.csv',index=False,encoding='utf-8-sig')
metrics=['output','backlog','experienced','episodes','repeat_members','end_active','peak_B','exposure_pct','burnout_person_days','lwi_members','lwi_events','lwi_repeat','lwi_end','lwi_person_days','lwi_lost_work_hours','lwi_peak_concurrent','mentor_hours']
s=[]
for name,d in df.groupby('scenario',sort=False):
 r={'scenario':name,'n':len(d),'integrated':(d.execution!='identical_no_event_path').sum(),'any_lwi_n':(d.lwi_members>0).sum(),'any_burnout_n':(d.experienced>0).sum(),'any_repeat_burnout_n':(d.repeat_members>0).sum(),'any_repeat_lwi_n':(d.lwi_repeat>0).sum()}
 for m in metrics:r.update({m+'_mean':d[m].mean(),m+'_p05':d[m].quantile(.05),m+'_p95':d[m].quantile(.95),m+'_min':d[m].min(),m+'_max':d[m].max(),m+'_sd':d[m].std(ddof=1) if len(d)>1 else 0})
 for role in ['UG','MS','PhD','PD']:
  for m in ['output','burnout','episodes','lwi']:r[role+'_'+m+'_mean']=d[role+'_'+m].mean()
 if len(d)>1:
  ci=binomtest(r['any_lwi_n'],len(d)).proportion_ci(.95,method='wilson');r['any_lwi_ci_low']=ci.low;r['any_lwi_ci_high']=ci.high
 s.append(r)
summary=pd.DataFrame(s);summary.to_csv(OUT/'mc_summary.csv',index=False,encoding='utf-8-sig')
# Pairwise contrasts for shared seeds and conditional effects among event paths
pairs=[]
for base,other in [('normal_history',x) for x in ['cycle_deadline','cycle_overload','cycle_leave']]+[('stress_current','stress_history'),('stress_history','stress_fast'),('stress_history','stress_slow'),('stress_slow','stress_fast')]:
 a=df[df.scenario==base].set_index('seed');b=df[df.scenario==other].set_index('seed');d=b.output-a.output; hit=(a.lwi_events>0)|(b.lwi_events>0);pairs.append(dict(base=base,other=other,n=len(d),delta_mean=d.mean(),delta_p05=d.quantile(.05),delta_p95=d.quantile(.95),pct_change=100*d.mean()/a.output.mean(),n_any_event=hit.sum(),delta_conditional_mean=d[hit].mean(),lwi_days_delta=(b.lwi_person_days-a.lwi_person_days).mean(),burnout_events_delta=(b.episodes-a.episodes).mean()))
pd.DataFrame(pairs).to_csv(OUT/'paired_comparison.csv',index=False,encoding='utf-8-sig')
print(summary[['scenario','n','integrated','output_mean','output_p05','output_p95','output_min','experienced_mean','episodes_mean','repeat_members_mean','end_active_mean','peak_B_mean','exposure_pct_mean','any_lwi_n','lwi_members_mean','lwi_events_mean','lwi_repeat_mean','lwi_end_mean','lwi_person_days_mean','lwi_peak_concurrent_max','any_repeat_burnout_n','any_repeat_lwi_n']].to_string(index=False))
print('\nPAIR\n',pd.DataFrame(pairs).to_string(index=False)); print('\nROLE\n',summary[['scenario']+[r+'_'+m+'_mean' for r in ['UG','MS','PhD','PD'] for m in ['output','burnout','episodes','lwi']]].to_string(index=False));print('max constraints',df[['max_balance_error','max_cap_violation','max_time_violation']].max().to_dict())
print('conditional',df[df.lwi_events>0].groupby('scenario')[['output','lwi_person_days','lwi_events','episodes','repeat_members','lwi_end']].mean().to_string())
