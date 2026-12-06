import pathlib,json,sys,itertools
import numpy as np,pandas as pd
R=pathlib.Path(__file__).resolve().parent; D=R.parent
sys.path.insert(0,str(D/'isdwr_v26'))
from observe import scores,KEYS
fit=json.loads((D/'cal01/observation_fit.json').read_text()); cut=np.array([fit['thresholds'][k] for k in KEYS]); target=np.array([fit['targets'][k] for k in KEYS]); jt=fit['targets']['burnout_joint']; rng=np.random.default_rng(603)
labels=['none','E_only','I_only','EI_only','C_only','EC_only','IC_only','EIC']; pair=[(0,1),(0,2),(1,2)]; names=['EI','EC','IC']; variants=['BASE','C+','G']; seeds=sorted(set.intersection(*(set(int(p.stem) for p in (R/'runs'/v).glob('*.npz')) for v in variants)))
rows=[]; stats=[]; boots={}; mats={}; details=[]; pairs=[]; corr=[]; B=[]
for v in variants:
 records=[]; matrices=[]; marg=[]; pstats=[]; rawcorr=[]; tr=[]
 for s in seeds:
  with np.load(R/'runs'/v/f'{s}.npz') as f: a=f['daily'][60:];r=json.loads(f['summary'].item())
  g=scores(a); pos=g>cut; e=pos[...,:3]; m=e[...,0].astype(int)+2*e[...,1]+4*e[...,2]; counts=np.bincount(m.ravel(),minlength=8); matrices.append(counts); marg.append(pos.mean(axis=(0,1))); records.append(r)
  # days are daily morning snapshots; run-level severe event count from original engine
  on=m==7; transitions=np.sum(~on[:-1]&on[1:],axis=0); off=np.sum(on[:-1]&~on[1:],axis=0); tr.append([np.any(on,axis=0).sum(),np.sum(on[0])+np.sum(transitions),np.sum((transitions+on[0])>1),np.sum(off),np.sum(on[-1])]);
  details.append(dict(variant=v,**{k:float(pos[...,i].mean()) for i,k in enumerate(KEYS)},joint=float(on.mean()),**dict(zip(labels,counts/len(m.ravel()))),**r))
  pstats.append(np.array([np.mean(e[...,i]&e[...,j]) for i,j in pair]));rawcorr.append(g[...,:3].reshape(-1,3))
 matrices=np.array(matrices); marg=np.array(marg); pstats=np.array(pstats); n=len(seeds); p=marg.mean(0); joint=matrices[:,7].sum()/matrices.sum(); probs=matrices.sum(0)/matrices.sum(); indep=np.prod(p[:3]); rmse=100*np.sqrt(np.mean((p-target)**2)); bi=rng.integers(0,n,(3000,n)); bp=marg[bi].mean(1); bj=matrices[bi,:,][...,7].sum(1)/matrices[bi].sum((1,2)); bl=bj/np.prod(bp[:,:3],axis=1); br=100*np.sqrt(np.mean((bp-target)**2,axis=1)); boots[v]=(bj,br); mats[v]=matrices
 def interval(x):return np.quantile(x,[.025,.975])
 df=pd.DataFrame(records); row=dict(variant=v,labs=n,graduates=n*6,**dict(zip(KEYS,p)),joint=joint,independence_expected=indep,lift=joint/indep,joint_lo=interval(bj)[0],joint_hi=interval(bj)[1],rmse_pp=rmse,rmse_lo=interval(br)[0],rmse_hi=interval(br)[1],lift_lo=interval(bl)[0],lift_hi=interval(bl)[1],output=df.output.mean(),processing_rate=(df.output/df.total_requested).mean(),grad_severe_rate=(df.MS_burnout+df.PhD_burnout).sum()/(6*n),all_severe_members=df.experienced.sum(),all_severe_episodes=df.episodes.sum(),all_repeat=df.repeat_members.sum(),all_end_active=df.end_active.sum(),lwi_members=df.lwi_members.sum(),lwi_events=df.lwi_events.sum(),lwi_person_days=df.lwi_person_days.sum(),max_balance_error=df.max_balance_error.max(),max_cap_violation=df.max_cap_violation.max(),max_time_violation=df.max_time_violation.max(),proxy_ever=np.sum(np.array(tr)[:,0]),proxy_episodes=np.sum(np.array(tr)[:,1]),proxy_repeat=np.sum(np.array(tr)[:,2]),proxy_end=np.sum(np.array(tr)[:,4])); rows.append(row)
 for k,x in zip(labels,probs):stats.append(dict(variant=v,pattern=k,proportion=x))
 for k,(i,j),pj in zip(names,pair,pstats.mean(0)):
  phi=(pj-p[i]*p[j])/np.sqrt(p[i]*(1-p[i])*p[j]*(1-p[j])); pairs.append(dict(variant=v,pair=k,joint=pj,independent=p[i]*p[j],phi=phi,conditional_i_given_j=pj/p[j],conditional_j_given_i=pj/p[i]))
 for k,(i,j) in zip(names,pair):corr.append(dict(variant=v,pair=k,pearson_score=np.corrcoef(np.concatenate(rawcorr).T)[i,j]))
 # source survey only marginals and triple available; exact pairwise and pattern data unidentified
pd.DataFrame(rows).to_csv(R/'summary.csv',index=False);pd.DataFrame(stats).to_csv(R/'patterns.csv',index=False);pd.DataFrame(pairs).to_csv(R/'pairwise.csv',index=False);pd.DataFrame(corr).to_csv(R/'score_correlations.csv',index=False);pd.DataFrame(details).to_csv(R/'lab_results.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False));print(pd.DataFrame(stats).pivot(index='pattern',columns='variant',values='proportion'));print(pd.DataFrame(pairs).to_string(index=False));print(pd.DataFrame(corr).to_string(index=False))
