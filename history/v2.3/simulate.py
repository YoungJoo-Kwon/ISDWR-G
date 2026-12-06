#!/usr/bin/env python3
"""ISDWR-G: deterministic fixed-step multi-agent simulation (parallel tasks)."""
import argparse, copy, json
from pathlib import Path
import numpy as np
import csv


def load(path):
    c=json.loads(Path(path).read_text(encoding='utf-8'))
    members=[]
    for m in c['members']:
        p=copy.deepcopy(c['defaults']); p.update({k:v for k,v in m.items() if k!='initial'}); p['initial'].update(m.get('initial',{})); members.append(p)
    ids=[p['id'] for p in members]; n=len(ids)
    if not n or len(set(ids))!=n: raise ValueError('Member IDs must be unique and nonempty')
    for key in ('contact','conflict'):
        a=np.asarray(c['networks'][key],float)
        if a.shape!=(n,n) or not np.isfinite(a).all() or (a<0).any() or np.any(np.diag(a)): raise ValueError(f'Invalid {key} matrix')
    if c['simulation']['dt_hours']<=0 or c['simulation']['days']<=0: raise ValueError('Time must be positive')
    if c['team']['allocation'] not in ('equal','performance','sustainable'): raise ValueError('Unknown allocation')
    for p in members:
        for k in ('Wmax','k','S_c','F_c','B_c','K_A','K_H','Q_c','tau_e','mood_tau'):
            if p[k]<=0: raise ValueError(f'{k} must be positive')
    return c,members


def simulate(c,members):
    s=c['simulation']; g=c['team']; n=len(members); ids=[p['id'] for p in members]
    cache={}
    def v(k):
        if k not in cache: cache[k]=np.array([p[k] for p in members],float)
        return cache[k]
    keys='x e S F B A Q V Y m'.split(); X={k:np.array([p['initial'][k] for p in members],float) for k in keys}; X['P']=np.zeros(n)
    C=np.array(c['networks']['contact'],float); K=np.array(c['networks']['conflict'],float)
    Cn=C/np.maximum(C.sum(axis=1,keepdims=True),1e-12)
    T=np.full((n,n),c['networks']['trust_initial'],float); np.fill_diagonal(T,0)
    dt=s['dt_hours']; end=24*s['days']; steps=int(np.ceil(end/dt)); sample=max(1,round(c['output']['sample_hours']/dt)); rows=[]; groups=[]; trust_rows=[]
    mentor=c.get('mentoring',{}); level=mentor.get('fraction',0.0); Kmentor=mentor.get('half_saturation',0.08)
    M=np.zeros((n,n)); budgets=np.array([level*mentor.get('role_multiplier',{}).get(p.get('role'),0) for p in members]); beta=np.array([mentor.get('max_gain',{}).get(p.get('role'),0) for p in members]); mentor_hours=np.zeros(n); gain_hours=np.zeros(n)
    for giver,receivers in mentor.get('links',{}).items():
        for receiver in receivers: M[ids.index(receiver),ids.index(giver)]=1/len(receivers)
    if not (0<=level<=1 and Kmentor>0 and np.all((budgets>=0)&(budgets<=1)) and np.all(beta>=0)): raise ValueError('Invalid mentoring parameters')
    skill=np.array([mentor.get("skill",{}).get(p.get("role"),1) for p in members]); armed=np.ones(n,bool); episodes=np.zeros(n,int); raw=np.zeros(n,int); prev=np.zeros(n,bool); events=[]; threshold=c["output"].get("episode_threshold",1); rearm=c["output"].get("episode_rearm",.8)
    initial_Q=X['Q'].sum(); demand_total=0.; peak=np.zeros(n); exposure=0; work_steps=0
    for step in range(steps+1):
        t=min(round(step*dt,10),end); day=int(t//24); hour=t%24
        work=float(day%7 not in s['weekend'] and s['work_start']<=hour<s['work_end'] and not s['break_start']<=hour<s['break_end'])
        u=np.full(n,work); R=1-u; avail=v('availability').copy(); ext=np.zeros(n)
        for event in c.get('events',[]):
            if event['start_hour']<=t<event['end_hour']:
                i=ids.index(event['member']); ext[i]+=event.get('stress_add',0); avail[i]*=event.get('availability_multiplier',1)
        x,e,S,F,B,A,Q,V,Y,m,P=(X[k] for k in keys+['P'])
        pot=v('Wmax')/(1+np.exp(np.clip(-v('k')*(x-v('xc')),-700,700)))
        if g['allocation']=='equal': score=np.ones(n)
        elif g['allocation']=='performance': score=pot**g['theta']
        else: score=pot**g['theta']*np.exp(np.clip(-g['mu_B']*B-g['nu_F']*F-g['zeta_Q']*Q/v('Wmax'),-700,0))
        score*=np.clip(avail,0,1); a=score/score.sum() if score.sum()>0 else np.ones(n)/n
        d=g['demand_per_work_hour']*work*a
        # H[i,j]: receiver i, provider j; provider time budget is conserved.
        need=np.maximum(g['support_threshold']-x,0)
        H=g['support_strength']*need[:,None]*Cn*T*np.clip(x[None,:],0,1)*work
        H*=np.minimum(1,g['support_budget']/np.maximum(H.sum(axis=0),1e-12))[None,:]
        hin=H.sum(axis=1); hout=H.sum(axis=0); gh=hin/(v('K_H')+hin)
        coord=np.clip(g['coordination_cost']*(Cn*(1-T+K)).sum(axis=1)*work,0,1)
        # Transfer rates Z[donor,recipient]; limit outflow to available queue.
        excess=np.maximum(Q-g['transfer_threshold']*v('Wmax'),0); Z=g['transfer_rate']*excess[:,None]*a[None,:]*work
        np.fill_diagonal(Z,0); Z*=np.minimum(1,Q/np.maximum(dt*Z.sum(axis=1),1e-12))[:,None]
        transfer=Z.sum(axis=0)-Z.sum(axis=1)
        h=min(dt,max(end-t,0))
        # Asynchronous guidance: recipient does not lose separate meeting time.
        mentor_out=np.minimum(budgets*u*np.clip(avail,0,1),np.maximum(0,1-hout-coord))* (M.sum(axis=0)>0)
        mentor_in=M@(mentor_out*skill)
        gain=beta*mentor_in/(Kmentor+mentor_in)
        cap=u*e*np.clip(avail,0,1)*np.minimum(v('Wmax'),pot*(1+gain))*np.maximum(0,1-hout-coord-mentor_out)
        mentor_hours+=h*mentor_out; gain_hours+=h*gain*work
        w=np.minimum(cap,np.maximum(0,Q/max(h,1e-12)+d+transfer)) if h else cap*0
        peak=np.maximum(peak,B)
        above=B>=threshold; raw+=above & ~prev; prev=above.copy(); armed |= B<=rearm; start=above & armed; episodes+=start; armed[start]=False
        for i in np.flatnonzero(start): events.append(dict(member=ids[i],hour=t,B=B[i]))
        if h and work: exposure+=np.count_nonzero(B>=1); work_steps+=1
        if step%sample==0 or step==steps:
            for i,id_ in enumerate(ids): rows.append({'hour':t,'member':id_,'work':work,'potential':pot[i],'rate':w[i],'allocation':a[i],'demand':d[i],'mentor_out':mentor_out[i],'mentor_in':mentor_in[i],'mentor_gain':gain[i],'support_in':hin[i],'support_out':hout[i],'transfer_net':transfer[i],**{k:X[k][i] for k in X}})
            groups.append({'hour':t,'rate':w.sum(),'cumulative':P.sum(),'queue':Q.sum(),'mean_x':x.mean(),'mean_B':B.mean(),'max_B':B.max(),'mean_F':F.mean(),'mean_trust':T[~np.eye(n,dtype=bool)].mean() if n>1 else 0,'demand_total':demand_total,'balance_error':initial_Q+demand_total-P.sum()-Q.sum()})
            for i in range(n if not c['output'].get('annual_stats',False) else 0):
                for j in range(n):
                    if i!=j and (step%max(1,round(1/dt))==0 or step==steps): trust_rows.append({'hour':t,'receiver':ids[i],'partner':ids[j],'trust':T[i,j]})
        if h==0: break
        gap=np.maximum(d-w,0); r=(Y+1e-6)/(V+1e-6); unfair=np.maximum(Cn@r-r,0)*(C.sum(axis=1)>0)
        diff=m[None,:]-m[:,None]; E=(Cn*(g['emotion_positive']*np.maximum(diff,0)-g['emotion_negative']*np.maximum(-diff,0))).sum(axis=1)*work
        e_target=np.clip(v('e0')+v('eta_d')*(d-w)/v('Wmax')+v('eta_m')*(x-v('x0')),0,1)*u
        dx=v('lambda_x')*(v('x0')-x)+v('alpha_A')*A/(v('K_A')+A)+v('alpha_H')*gh+v('alpha_E')*E+v('alpha_R')*R-v('alpha_S')*(S/v('S_c'))**v('n_S')-v('alpha_F')*(F/v('F_c'))**v('n_F')-v('alpha_B')*B/(v('B_c')+B)
        ds=ext+u*(v('stress_base')+v('stress_gap')*gap/v('Wmax')+v('stress_queue')*Q/(v('Q_c')*v('Wmax')+Q)+v('stress_unfair')*unfair+v('stress_conflict')*(Cn*K).sum(axis=1))+v('stress_help')*hout-(v('r_S')+v('rho_SR')*R+v('rho_SH')*gh)*S
        df=v('a_F')*u*(e**v('gamma')+hout)-(v('r_F_work')*u+v('r_F_rest')*R)*F
        db=v('a_B')*np.maximum(F-v('F_c'),0)+v('b_B')*np.maximum(S-v('S_c'),0)-(v('r_B')+v('rho_BR')*R)*B
        da=v('eta_A')*v('meaning')*w/v('Wmax')+g['group_achievement']*v('belonging')*w.sum()/v('Wmax').sum()-v('lambda_A')*A
        rates=dict(x=dx,e=(e_target-e)/v('tau_e'),S=ds,F=df,B=db,A=da,Q=d+transfer-w,V=u*e+hout-v('lambda_V')*V,Y=v('reward_rate')*w/v('Wmax')-v('lambda_Y')*Y,m=(np.tanh(x)-m)/v('mood_tau'),P=w)
        for k,rate in rates.items():
            X[k]=X[k]+h*rate
            if k=='e': X[k]=np.clip(X[k],0,1)
            elif k not in ('x','m'): X[k]=np.maximum(X[k],0)
            if not np.isfinite(X[k]).all(): raise RuntimeError(f'Nonfinite {k} at {t}; reduce dt')
        T=np.clip(T+h*(v('trust_gain')[:,None]*H*(1-T)-v('trust_loss')[:,None]*K*Cn*T*work),0,1); np.fill_diagonal(T,0)
        demand_total+=h*d.sum()
        if abs(initial_Q+demand_total-X['P'].sum()-X['Q'].sum())>1e-6*max(1,demand_total): raise RuntimeError('Work conservation failed; reduce dt')
    return rows,groups,(dict(episodes=episodes,raw=raw,events=events,peak=peak,exposure=exposure,work_steps=work_steps,mentor_hours=mentor_hours,gain_hours=gain_hours) if c['output'].get('annual_stats',False) else trust_rows)


def write_csv(path,rows):
    if not rows: return
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def run(config,out,compare=False,plots=True):
    c,m=load(config); out=Path(out); out.mkdir(parents=True,exist_ok=True)
    policies=['equal','performance','sustainable'] if compare else [c['team']['allocation']]; summary=[]; series={}
    for policy in policies:
        c['team']['allocation']=policy; folder=out/policy; folder.mkdir(exist_ok=True)
        rows,groups,trust=simulate(c,m); series[policy]=groups
        for name,data in [('individual.csv',rows),('team.csv',groups),('trust.csv',trust)]: write_csv(folder/name,data)
        last=groups[-1]; summary.append({'policy':policy,'cumulative':last['cumulative'],'queue':last['queue'],'mean_B_end':last['mean_B'],'max_B_peak':max(r['max_B'] for r in groups),'balance_error':last['balance_error']})
        if plots:
            import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
            fig,ax=plt.subplots(4,1,figsize=(10,11),sharex=True)
            for p in m:
                rr=[r for r in rows if r['member']==p['id']]; t=[r['hour']/24 for r in rr]
                for a,k in zip(ax,['potential','rate','B','x']): a.plot(t,[r[k] for r in rr],label=p['id'])
            for a,y in zip(ax,['Potential work rate','Actual work rate','Long-term depletion','Latent state']): a.set_ylabel(y); a.grid(alpha=.2)
            ax[0].legend(ncol=len(m)); ax[-1].set_xlabel('Days'); fig.tight_layout(); fig.savefig(folder/'individual.png',dpi=150); plt.close(fig)
    write_csv(out/'summary.csv',summary)
    if plots:
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(3,1,figsize=(10,9),sharex=True)
        for policy,rr in series.items():
            for a,k in zip(ax,['cumulative','queue','max_B']): a.plot([r['hour']/24 for r in rr],[r[k] for r in rr],label=policy)
        for a,y in zip(ax,['Cumulative output','Backlog','Maximum depletion']): a.set_ylabel(y); a.grid(alpha=.2); a.legend()
        ax[-1].set_xlabel('Days'); fig.tight_layout(); fig.savefig(out/'comparison.png',dpi=150); plt.close(fig)
    print(json.dumps(summary,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--config',default=str(Path(__file__).with_name('config.json'))); parser.add_argument('--out',default='results'); parser.add_argument('--compare',action='store_true'); parser.add_argument('--no-plots',action='store_true'); args=parser.parse_args(); run(args.config,args.out,args.compare,not args.no_plots)
