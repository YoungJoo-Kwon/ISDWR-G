"""Monte Carlo scenario runner. Each scenario uses the same sequence of seeds."""
import argparse,json
from pathlib import Path
from simulate import load,run,write_csv,ROOT
import numpy as np

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',default=str(ROOT/'config.json'));ap.add_argument('--scenarios',default=str(ROOT/'scenarios.json'));ap.add_argument('--out',default='annual_results');ap.add_argument('--days',type=int);ap.add_argument('--only',nargs='+');ap.add_argument('--repeats',type=int,default=1);a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True);results=[]
    if a.repeats<1:ap.error('positive repeats required')
    for s in json.loads(Path(a.scenarios).read_text()):
        if a.only and s['name'] not in a.only:continue
        for j in range(a.repeats):
            c,m=load(a.config);c['team'].update(s.get('team',{}));c['lwi'].update(s.get('lwi',{}));c['seed']+=j;c['schedule']=s.get('schedule',c.get('schedule',{}))
            if a.days is not None:c['simulation']['days']=a.days
            for p in m:
                for k in ['r_B','rho_BR','r_F_rest','rho_SR']:p[k]*=s.get('recovery',1)
            result=run(c,m,out/s['name']/f'run_{j:04d}');results.append(dict(scenario=s['name'],seed=c['seed'],**result));print(s['name'],j,result,flush=True)
    if not results:ap.error('No matching scenarios')
    write_csv(out/'annual_summary.csv',results)
    stats=[]
    for name in sorted(set(r['scenario'] for r in results)):
        rr=[r for r in results if r['scenario']==name]; row=dict(scenario=name,n=len(rr))
        for k in ['output','experienced','episodes','lwi_members','lwi_events','lwi_person_days','lwi_peak_concurrent']:
            x=[r[k] for r in rr];row.update({k+'_mean':np.mean(x),k+'_p05':np.quantile(x,.05),k+'_p95':np.quantile(x,.95)})
        stats.append(row)
    write_csv(out/'ensemble_summary.csv',stats)
if __name__=='__main__':main()
