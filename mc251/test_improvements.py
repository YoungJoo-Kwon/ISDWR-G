from simulate import load,run
from lwi import LWI
from schedule import daily_factors
from fastdriver import mentor_weights
import numpy as np
import json

def main():
 c,m=load('config.json'); cfg=c['lwi'];cfg.update(baseline_day=100,hazard_cap_day=100,leave_median_days=1,leave_log_sigma=0,return_days=2)
 l=LWI(cfg,1,42); a=np.array([False]); zero=np.zeros(1); high=np.array([2.]);ids=['test']; assert l.update(0,1,zero,zero,a,a,1,ids,zero)[0]==0
 cfg['baseline_day']=0
 for day in range(1,5): assert l.update(day*24,1,high,zero,a,a,1,ids,zero)[0]==0
 for day in [5,6]: assert l.update(day*24,1,zero,zero,a,a,1,ids,zero)[0]==0
 assert np.isclose(l.update(7*24,1,zero,zero,a,a,1,ids,zero)[0],.3)
 assert np.isclose(l.update(8*24,1,zero,zero,a,a,1,ids,zero)[0],.65)
 assert l.update(9*24,1,zero,zero,a,a,1,ids,zero)[0]==1
 print('PASS readiness gate and delayed return')
 M=np.zeros((3,3));M[1:,0]=.5
 assert np.allclose(mentor_weights(M,np.array([1.,1.,0.]))[:,0],[0,1,0])
 assert np.allclose(mentor_weights(M,np.array([1.,1.,.5]))[:,0],[0,2/3,1/3])
 assert not mentor_weights(M,np.array([0.,1.,1.])).any()
 print('PASS mentoring reallocation and absent mentor')
 c,m=load('config.json');c['simulation']['days']=365
 for s in json.load(open('scenarios.json'))[-3:]:
  c['schedule']=s['schedule']; f,r,closed=daily_factors(c); work=~np.isin(np.arange(365)%7,c['simulation']['weekend']);assert np.isclose(f[work&~closed].sum(),work.sum());print('PASS annual demand schedule',s['name'])
 c,m=load('config.json');c['simulation']['days']=7;c['lwi']['baseline_day']=0
 # Partial availability and one absent mentee.
 m[0]['availability']=.3;m[1]['availability']=0
 r=run(c,m,'tests/partial');assert r['max_time_violation']<1e-9 and abs(r['balance_error'])<1e-7
 print('PASS partial availability and conservation',r)
 c,m=load('config.json');c['simulation']['days']=28;c['lwi']['baseline_day']=0;c['schedule']=json.load(open('scenarios.json'))[-3]['schedule'];r=run(c,m,'tests/cycle');assert abs(r['total_requested']-13.4*20*8)<1e-6 and abs(r['balance_error'])<1e-7
 print('PASS cycle integration',r)
if __name__=='__main__':main()
