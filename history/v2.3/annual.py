import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from simulate import load,write_csv
from fastdriver import simulate
ROOT=Path(__file__).parent

def run(s):
 c,m=load(ROOT/'config.json');c['team'].update(allocation=s['policy'],demand_per_work_hour=s['demand']);c['mentoring']['fraction']=s['fraction']
 for p in m:
  for k in ['r_B','rho_BR','r_F_rest','rho_SR']:p[k]*=s['recovery']
 rows,g,st=simulate(c,m);last=g[-1];hrs=st['work_steps']*c['simulation']['dt_hours'];b=np.array([r['B'] for r in rows[-len(m):]]);ep=st['episodes'];raw=st['raw'];out=dict(**s,output=last['cumulative'],rate=last['cumulative']/hrs,backlog=last['queue'],experienced=int((ep>0).sum()),episodes=int(ep.sum()),raw_crossings=int(raw.sum()),repeat_members=int((ep>1).sum()),end_depleted=int((b>=1).sum()),peak_B=st['peak'].max(),exposure_pct=100*st['exposure']/(len(m)*st['work_steps']),balance_error=last['balance_error'],mentor_hours=st['mentor_hours'].sum());write_csv(ROOT/(s['name']+'_members.csv'),[dict(member=p['id'],role=p['role'],output=rows[-len(m)+i]['P'],episodes=ep[i],raw_crossings=raw[i],peak_B=st['peak'][i],end_B=b[i]) for i,p in enumerate(m)]);write_csv(ROOT/(s['name']+'_daily.csv'),g);write_csv(ROOT/(s['name']+'_events.csv'),st['events']);print(out,flush=True);return out
if __name__=='__main__':
 results=[run(s) for s in json.loads((ROOT/'scenarios.json').read_text())]
 write_csv(ROOT/'annual_summary.csv',results)
