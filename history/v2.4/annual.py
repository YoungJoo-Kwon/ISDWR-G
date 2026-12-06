"""Batch scenarios with external JSON settings."""
import argparse,json
from pathlib import Path
from simulate import load,run,write_csv,ROOT

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',default=str(ROOT/'config.json'));ap.add_argument('--scenarios',default=str(ROOT/'scenarios.json'));ap.add_argument('--out',default='annual_results');ap.add_argument('--days',type=int);ap.add_argument('--only',nargs='+');a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True);results=[]
    for s in json.loads(Path(a.scenarios).read_text()):
        if a.only and s['name'] not in a.only:continue
        c,m=load(a.config);c['team'].update(allocation=s['policy'],demand_per_work_hour=s['demand']);c['mentoring']['fraction']=s['fraction'];c['workload']['role_weights']['UG']=s['ug_ratio'];c['workload']['ug_max_relative_to_ms']=s.get('ug_cap',.3)
        if a.days is not None:
            if a.days<=0:ap.error('--days must be positive')
            c['simulation']['days']=a.days
        for p in m:
            for k in ['r_B','rho_BR','r_F_rest','rho_SR']:p[k]*=s['recovery']
        result=run(c,m,out/s['name']);results.append(dict(**s,**result));print(s['name'],result,flush=True)
    if not results:ap.error('No matching scenarios')
    write_csv(out/'annual_summary.csv',results)
if __name__=='__main__':main()
