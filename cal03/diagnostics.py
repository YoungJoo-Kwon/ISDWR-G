import sys,pathlib,json,numpy as np,pandas as pd
R=pathlib.Path(__file__).resolve().parent; D=R.parent;sys.path.insert(0,str(D/'isdwr_v26'));from observe import scores,KEYS
fit=json.loads((D/'cal01/observation_fit.json').read_text());cut=np.array([fit['thresholds'][k] for k in KEYS]);t=np.array([fit['targets'][k] for k in KEYS]);jt=fit['targets']['burnout_joint'];rng=np.random.default_rng(60301)
variants=['BASE','C+','G']; rows=[]; daily=[]; temp=[]; store={}; pair_names=['EI','EC','IC']
for v in variants:
 arrays=[]
 for p in sorted((R/'runs'/v).glob('*.npz')):
  with np.load(p) as f: a=f['daily'][60:];arrays.append(scores(a))
 g=np.stack(arrays);p=g>cut;j=p[...,:3].all(-1); m=p.mean((1,2));l=j.mean((1,2));store[v]=(m,l)
 for day in range(7):
  sel=np.arange(60,365)%7==day; daily.append(dict(variant=v,weekday_index=day,**dict(zip(KEYS,p[:,sel].mean((0,1,2)))),joint=j[:,sel].mean()))
 for w in [1,7,14,30]:
  cs=np.concatenate([np.zeros_like(g[:,:1]),np.cumsum(g,axis=1)],axis=1); gg=(cs[:,w:]-cs[:,:-w])/w; pp=gg>cut; pj=pp[...,:3].all(-1); temp.append(dict(variant=v,window_days=w,**dict(zip(KEYS,pp.mean((0,1,2)))),joint=pj.mean()))
 # Between-person and within-person correlations of scores (descriptive)
 person=g[...,:3].mean(1); within=g[...,:3]-person[:,None];
 for k,(i,jj) in zip(pair_names,[(0,1),(0,2),(1,2)]):
  rows.append(dict(variant=v,pair=k,between_person=np.corrcoef(person.reshape(-1,3).T)[i,jj],within_person=np.corrcoef(within.reshape(-1,3).T)[i,jj]))
bi=rng.integers(0,len(store['BASE'][0]),(5000,len(store['BASE'][0])));compare=[]
for v in ['C+','G']:
 a,j=store[v];b,k=store['BASE']; rm=lambda a:100*np.sqrt(np.mean((a-t)**2,axis=-1)); dd=rm(a[bi].mean(1))-rm(b[bi].mean(1)); jj=(j[bi].mean(1)-k[bi].mean(1))*100; ee=(abs(j[bi].mean(1)-jt)-abs(k[bi].mean(1)-jt))*100
 compare.append(dict(variant=v,rmse_delta_pp=rm(a.mean(0))-rm(b.mean(0)),rmse_delta_lo=np.quantile(dd,.025),rmse_delta_hi=np.quantile(dd,.975),joint_delta_pp=(j.mean()-k.mean())*100,joint_delta_lo=np.quantile(jj,.025),joint_delta_hi=np.quantile(jj,.975),abs_joint_error_delta_pp=(abs(j.mean()-jt)-abs(k.mean()-jt))*100,abs_joint_error_delta_lo=np.quantile(ee,.025),abs_joint_error_delta_hi=np.quantile(ee,.975)))
for file,data in [('day_of_week',daily),('window_sensitivity',temp),('within_between',rows),('paired_bootstrap',compare)]:
 df=pd.DataFrame(data);df.to_csv(R/(file+'.csv'),index=False);print(file,df.to_string(index=False))
