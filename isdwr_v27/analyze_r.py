"""CAL03-R: equal marginal calibration on disjoint simulated labs; joint held out."""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from observe import KEYS
from burnout_state import score_variants,slow_states,DEFAULT
ROOT=Path(__file__).resolve().parent
KEY3=KEYS[:3]

def metrics(g, cut, start=60):
    q=g[:,start:,:,:3];p=q>cut[:3];j=p.all(-1)
    per=p.mean((1,2));joint=j.mean((1,2));m=per.mean(0);v=joint.mean();l=v/max(np.prod(m),1e-15)
    day=np.arange(start,g.shape[1]);wday=np.array([j[:,day%7==i].mean() for i in range(7)])
    onset=j[:,1:] & ~j[:,:-1]; ep=onset.sum(axis=1)+j[:,0].astype(int)
    pers=q.mean(1);within=q-pers[:,None]
    ic=lambda x:np.corrcoef(x.reshape(-1,3).T)[1,2]
    # absolute within-person daily change, expressed relative to pooled score SD
    diff=np.abs(np.diff(q,axis=1)).mean((0,1,2))/np.maximum(q.std((0,1,2)),1e-12)
    # proportions of lag-1 discordance of binary indicators
    flicker=(j[:,1:]!=j[:,:-1]).mean()
    return dict(exhaustion=m[0],inefficacy=m[1],cynicism=m[2],joint=v,lift=l,weekday_amplitude=float(np.ptp(wday)),weekday=wday,within_IC=ic(within),between_IC=ic(pers),I_daily_change_sd=diff[1],C_daily_change_sd=diff[2],joint_daily_switch=flicker,proxy_ever=int((ep>0).sum()),proxy_episodes=int(ep.sum()),proxy_repeat=int((ep>1).sum()),lab_m=per,lab_joint=joint)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('runs');ap.add_argument('--out',required=True);ap.add_argument('--train',type=int,default=30);ap.add_argument('--burn-in',type=int,default=60);a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    files=sorted(Path(a.runs).glob('*.npz')); assert len(files)>a.train>=2
    roles=[p['role'] for p in json.loads((ROOT/'config.json').read_text())['members']];ix=np.isin(roles,['MS','PhD']);states=[];drivers=[];summaries=[]
    for f in files:
      with np.load(f) as r:
        s,d=r['daily'],r['drivers'];su=json.loads(str(r['summary']));assert np.isclose(d[:,:,1].sum(),su['output'],rtol=1e-10);assert d[:,:,2].max()<=8+1e-9;assert np.isclose(d[:,:,6].sum()/24,su['lwi_person_days'],atol=1e-7)
        states.append(s[:,ix]);drivers.append(d[:,ix]);summaries.append(su)
    s=np.stack(states);d=np.stack(drivers);target_data=json.loads((ROOT/'targets.json').read_text())['domestic_graduate'];target=np.array([target_data[k] for k in KEY3]);jt=target_data['burnout_joint'];lt=jt/target.prod();legacy=json.loads((ROOT/'legacy_observation_fit.json').read_text());old=np.array([legacy['thresholds'][k] for k in KEY3]);variants=score_variants(s,d)
    # Half-life sensitivity prespecified, not selected using test data.
    for label,hi,hc in [('R4_fast',7,14),('R4_slow',30,60)]:
      variants[label]=score_variants(s,d,{'I_half_days':hi,'C_half_days':hc})['R4']
    variants={'R0_legacy':variants['R0'],**variants};rows=[];week=[];cuts={};pairs=[];stats={};patterns=[]
    rng=np.random.default_rng(60327);idx=rng.integers(0,len(files)-a.train,(3000,len(files)-a.train))
    for name,g in variants.items():
      cut=old if name=='R0_legacy' else np.quantile(g[:a.train,a.burn_in:,:,:3].reshape(-1,3),1-target,axis=0).diagonal()
      # np.quantile returns matrix (quantile, feature); diagonal matches each target
      cuts[name]=dict(zip(KEY3,cut.tolist()));
      for split,gg in [('train',g[:a.train]),('test',g[a.train:])]:
        m=metrics(gg,cut,a.burn_in);lab_m=m.pop('lab_m');lab_j=m.pop('lab_joint');wd=m.pop('weekday');m.update(variant=name,split=split,labs=len(gg),graduates=len(gg)*int(ix.sum()),rmse_pp=float(100*np.sqrt(np.mean((lab_m.mean(0)-target)**2))),joint_error_pp=100*(m['joint']-jt),lift_error=m['lift']-lt)
        if split=='test':
          bm=lab_m[idx].mean(1);bj=lab_j[idx].mean(1);bl=bj/np.maximum(np.prod(bm,axis=1),1e-15);br=100*np.sqrt(np.mean((bm-target)**2,axis=1));stats[name]=(bm,bj,bl,br)
          for label,arr in [('joint',bj),('lift',bl),('rmse_pp',br)]:m[label+'_lo'],m[label+'_hi']=np.quantile(arr,[.025,.975])
        rows.append(m)
        for k,v in enumerate(wd):week.append(dict(variant=name,split=split,weekday=k,joint=v))
        p=gg[:,a.burn_in:,:,:3]>cut
        for code in range(8):
          pattern=np.array([(code>>k)&1 for k in range(3)],bool);patterns.append(dict(variant=name,split=split,pattern=''.join(str(int(x)) for x in pattern),fraction=np.all(p==pattern,axis=-1).mean()))
    b=stats['R0'];
    for v,st in stats.items():
      for label,delta in [('rmse_delta_pp',st[3]-b[3]),('absolute_joint_error_delta_pp',100*(abs(st[1]-jt)-abs(b[1]-jt))),('absolute_lift_error_delta',abs(st[2]-lt)-abs(b[2]-lt))]:
        pairs.append(dict(variant=v,metric=label,bootstrap_mean=delta.mean(),lo=np.quantile(delta,.025),hi=np.quantile(delta,.975)))
    pd.DataFrame(rows).to_csv(out/'summary.csv',index=False);pd.DataFrame(week).to_csv(out/'weekday.csv',index=False);pd.DataFrame(pairs).to_csv(out/'paired_bootstrap.csv',index=False);pd.DataFrame(patterns).to_csv(out/'patterns.csv',index=False);pd.DataFrame(summaries).to_csv(out/'lab_results.csv',index=False)
    (out/'thresholds.json').write_text(json.dumps(dict(targets={**dict(zip(KEY3,target.tolist())), 'joint':jt,'lift':lt},fit=cuts,train_seeds=[int(x.stem) for x in files[:a.train]],test_seeds=[int(x.stem) for x in files[a.train:]],burn_in=a.burn_in,config=DEFAULT),indent=2))
    np.savez_compressed(out/'graduate_daily.npz',states=s,drivers=d,slow=slow_states(d),seeds=np.array([int(x.stem) for x in files]))
    print(pd.DataFrame(rows).query("split=='test'")[['variant','exhaustion','inefficacy','cynicism','joint','lift','rmse_pp','weekday_amplitude','within_IC','joint_daily_switch','proxy_episodes','proxy_repeat','joint_lo','joint_hi']].to_string(index=False))
    print('labs',len(files),'max_balance',max(r['max_balance_error'] for r in summaries),'max_cap',max(r['max_cap_violation'] for r in summaries),'max_time',max(r['max_time_violation'] for r in summaries))
if __name__=='__main__':main()
