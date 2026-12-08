#!/usr/bin/env python3
"""ISDWR-G v2.5.1: single scenario CLI and shared configuration utilities."""
import argparse, copy, csv, json
from pathlib import Path
import numpy as np
from fastdriver import simulate
ROOT=Path(__file__).resolve().parent

def load(path):
    c=json.loads(Path(path).read_text(encoding='utf-8')); members=[]
    for m in c['members']:
        p=copy.deepcopy(c['defaults']);p.update({k:v for k,v in m.items() if k!='initial'});p['initial'].update(m.get('initial',{}));members.append(p)
    ids=[p['id'] for p in members];n=len(ids)
    if not n or len(set(ids))!=n: raise ValueError('Unique member IDs required')
    for key in ('contact','conflict'):
        a=np.asarray(c['networks'][key],float)
        if a.shape!=(n,n) or not np.isfinite(a).all() or (a<0).any() or np.any(np.diag(a)):raise ValueError(f'Invalid {key}')
    s=c['simulation'];dt=s['dt_hours']
    if not 0<dt<=.25 or s['days']<=0 or int(s['days'])!=s['days'] or any(abs(v/dt-round(v/dt))>1e-7 for v in [24,s['work_start'],s['work_end'],s['break_start'],s['break_end']]):raise ValueError('dt must align with day and schedule boundaries; 0 < dt <= .25')
    if not 0<=s['work_start']<=s['break_start']<=s['break_end']<=s['work_end']<=24:raise ValueError('Invalid schedule')
    for p in members:
        for k in ('Wmax','k','S_c','F_c','B_c','K_A','K_H','Q_c','tau_e','mood_tau'):
            if not np.isfinite(p[k]) or p[k]<=0:raise ValueError(f'Invalid {k}')
        if not 0<=p['availability']<=1:raise ValueError('Invalid availability')
        for k,v in {'stress_mode':0,'stress_fast_gain':1.,'stress_memory_hours':24.,'stress_rest_scale':1.,'stress_carry_fraction':0.}.items(): p.setdefault(k,v)
        for k in ('stress_fast_gain','stress_rest_scale','stress_carry_fraction'):
            if not 0<=p[k]<=1: raise ValueError(f'Invalid {k}')
        if p['stress_mode'] not in (0,1) or not np.isfinite(p['stress_memory_hours']) or p['stress_memory_hours']<=0: raise ValueError('Invalid stress configuration')
    if len({p['stress_mode'] for p in members})!=1: raise ValueError('Mixed stress modes unsupported')
    if c['team']['allocation'] not in ('equal','performance','sustainable'):raise ValueError('Invalid policy')
    if c['team']['demand_per_work_hour']<0:raise ValueError('Negative demand')
    return c,members

def write_csv(path,rows,fields=None):
    if fields is None: fields=list(rows[0]) if rows else []
    with Path(path).open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)

def run(c,m,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rows,g,st=simulate(c,m);last=g[-1];hrs=st['work_steps']*c['simulation']['dt_hours'];ep=st['episodes'];b=np.array([r['B'] for r in rows[-len(m):]])
    summary=dict(output=last['cumulative'],rate=last['cumulative']/max(hrs,1e-12),backlog=last['queue'],experienced=int((ep>0).sum()),experienced_pct=100*(ep>0).mean(),episodes=int(ep.sum()),repeat_members=int((ep>1).sum()),end_active=int(st['active_episode'].sum()),peak_B=float(st['peak'].max()),exposure_pct=100*st['exposure']/max(1,len(m)*st['work_steps']),balance_error=last['balance_error'],mentor_hours=st['mentor_hours'].sum(),max_cap_violation=st['max_cap_violation'])
    summary.update(max_time_violation=st['max_time_violation'],total_requested=st['total_requested'])
    lwi=st["lwi"]; summary.update(lwi_members=int((lwi.count>0).sum()),lwi_events=int(lwi.count.sum()),lwi_repeat=int((lwi.count>1).sum()),lwi_end=int((lwi.z==3).sum()),lwi_person_days=float(lwi.hours.sum()/24),lwi_lost_work_hours=float(lwi.lost.sum()),lwi_peak_concurrent=lwi.peak)
    members=[dict(member=p['id'],role=p['role'],Wmax=p['Wmax'],alpha_S=p['alpha_S'],output=rows[-len(m)+i]['P'],new_work=st['assigned'][i],incoming_transfer=st['incoming'][i],net_transfer=st['transfer'][i],episodes=int(ep[i]),raw_crossings=int(st['raw'][i]),peak_B=st['peak'][i],end_B=b[i],episode_hours=st['episode_hours'][i],mentor_hours=st['mentor_hours'][i],research_hours=st['research_hours'][i],learning_hours=st['learning_hours'][i],rest_hours=st['rest_hours'][i]) for i,p in enumerate(m)]
    for i,r in enumerate(members):r.update(lwi_events=int(lwi.count[i]),lwi_days=float(lwi.hours[i]/24),end_Z=int(lwi.z[i]),lost_work_hours=float(lwi.lost[i]))
    write_csv(out/'lwi_events.csv',lwi.events,['member','start_hour','end_hour','duration_hours','status']);write_csv(out/'members.csv',members);write_csv(out/'daily.csv',g);write_csv(out/'individual_daily.csv',rows);write_csv(out/'events.csv',st['events'],['member','start_hour','end_hour','duration_hours','status']);write_csv(out/'summary.csv',[summary]);(out/'effective_config.json').write_text(json.dumps({**c,'members':m},indent=2),encoding='utf-8');return summary

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--config',default=str(ROOT/'config.json'));ap.add_argument('--out',default='results');ap.add_argument('--days',type=int);a=ap.parse_args();c,m=load(a.config)
    if a.days is not None:
        if a.days<=0:ap.error('--days must be positive')
        c['simulation']['days']=a.days
    print(run(c,m,a.out))
