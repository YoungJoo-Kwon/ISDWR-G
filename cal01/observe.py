"""Exploratory proxy observation calibration; not validated clinical scales."""
import numpy as np,json,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parent
KEYS=['exhaustion','inefficacy','cynicism','depression_screen','anxiety_screen']
def scores(a):
 B,S,F,x,A=np.moveaxis(a,-1,0)
 # fixed exploratory loadings, not estimated psychometric relationships
 return np.stack([B,-A,-x,B+.5*S-.25*x,S+.25*F],axis=-1)
def assess(a,cut):
 pos=scores(a)>cut
 out={k:float(pos[...,i].mean()) for i,k in enumerate(KEYS)}
 out['burnout_joint']=float(np.all(pos[...,:3],axis=-1).mean());return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('directory');p.add_argument('--burn-in',type=int,default=60);a=p.parse_args();d=Path(a.directory);x=np.load(d/'graduate_daily.npy');x=x[:,a.burn_in:];assert len(x)>=2 and x.shape[1]>0
 # Split by lab, not random person-days. Same day weighting across labs.
 n=max(1,int(len(x)*.7));train=x[:n];test=x[n:];target=json.loads((ROOT/'targets.json').read_text())['domestic_graduate'];cut=np.array([np.quantile(scores(train)[...,i],1-target[k]) for i,k in enumerate(KEYS)])
 result={'thresholds':dict(zip(KEYS,cut.tolist())),'train_labs':n,'test_labs':len(test),'training':assess(train,cut),'heldout_simulated_labs':assess(test,cut),'targets':{k:target[k] for k in KEYS+['burnout_joint']},'warning':'Marginal threshold matching only; joint burnout is checked not forced; heldout simulations are not independent real data.'};(d/'observation_fit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
