import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from simulate import load,simulate,write_csv
ROOT=Path(__file__).parent

def run_one(spec):
    c,m=load(ROOT/'config.json'); c['simulation']['days']=365; c['simulation']['dt_hours']=spec.get('dt_hours',0.1); c['output']['sample_hours']=24; c['output']['annual_stats']=True
    c['team']['allocation']=spec['policy']; c['team']['demand_per_work_hour']=spec['demand']
    c['mentoring']['fraction']=spec.get('mentoring_fraction',0.1)
    for p in m:
        for k in ['r_B','rho_BR','r_F_rest','rho_SR']: p[k]*=spec['recovery']
    rows,groups,stats=simulate(c,m)
    b=np.array([r['B'] for r in rows]).reshape(-1,len(m)); work=np.array([r['work'] for r in rows]).reshape(-1,len(m))[:,0].astype(bool)
    threshold=1.0; last=groups[-1]; dt=c['simulation']['dt_hours']; hours=stats['work_steps']*dt
    result=dict(mentoring_fraction=c['mentoring']['fraction'],mentor_hours=stats['mentor_hours'].sum(),dt_hours=dt,scenario=spec['name'],policy=spec['policy'],demand=spec['demand'],recovery=spec['recovery'],output=last['cumulative'],backlog=last['queue'],mean_rate=last['cumulative']/hours,capacity_pct=100*last['cumulative']/(hours*sum(p['Wmax'] for p in m)),ever_depleted_pct=100*(stats['peak']>=threshold).mean(),end_depleted_pct=100*(b[-1]>=threshold).mean(),work_exposure_pct=100*stats['exposure']/(len(m)*stats['work_steps']),mean_B_end=b[-1].mean(),peak_B=stats['peak'].max(),balance_error=last['balance_error'])
    write_csv(ROOT/(spec['name']+'_members.csv'),[dict(member=p['id'],role=p['role'],output=rows[-len(m)+i]['P'],peak_B=stats['peak'][i],end_B=b[-1,i],mentor_hours=stats['mentor_hours'][i],mean_gain=stats['gain_hours'][i]/hours) for i,p in enumerate(m)]); write_csv(ROOT/(spec['name']+'_daily.csv'),[r for r in groups if abs(r['hour']%24)<1e-8]); write_csv(ROOT/(spec['name']+'_summary.csv'),[result]); return result
if __name__=='__main__':
    specs=json.loads((ROOT/'scenarios.json').read_text())
    with ProcessPoolExecutor(max_workers=5) as pool: results=list(pool.map(run_one,specs))
    write_csv(ROOT/'annual_summary.csv',results); print(json.dumps(results,indent=2))
