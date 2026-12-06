import numpy as np
from simulate import load,run
from lwi import LWI
from pathlib import Path

def main():
 c,m=load('config.json');c['simulation']['days']=2;c['lwi'].update(baseline_day=100,hazard_cap_day=100,leave_median_days=90,leave_log_sigma=0)
 r=run(c,m,'tests/all_absent');assert r['lwi_members']==10 and r['output']==0 and r['mentor_hours']==0 and abs(r['balance_error'])<1e-8 and abs(r['lwi_person_days']-20)<1e-8 and abs(r['backlog']-(10+13.4*16))<1e-8
 c['lwi'].update(leave_median_days=1,return_days=2,return_ready_days=1);l=LWI(c['lwi'],1,42);a=np.array([False]);B=np.array([0.]);S=B.copy();ids=['test'];assert l.update(0,1,B,S,a,a,1,ids)[0]==0
 l.c['baseline_day']=0;assert np.isclose(l.update(24,1,B,S,a,a,1,ids)[0],.3);assert np.isclose(l.update(48,1,B,S,a,a,1,ids)[0],.65);assert l.update(72,1,B,S,a,a,1,ids)[0]==1
 assert l.count[0]==1 and len(l.events)==1
 print('PASS: full absence, conservation, no mentoring, leave/return transitions')
if __name__=='__main__':main()
