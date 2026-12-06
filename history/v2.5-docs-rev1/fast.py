import numpy as np
from numba import njit
PARAMS=['B_c', 'F_c', 'K_A', 'K_H', 'Q_c', 'S_c', 'Wmax', 'a_B', 'a_F', 'alpha_A', 'alpha_B', 'alpha_E', 'alpha_F', 'alpha_H', 'alpha_R', 'alpha_S', 'b_B', 'belonging', 'e0', 'eta_A', 'eta_d', 'eta_m', 'gamma', 'k', 'lambda_A', 'lambda_V', 'lambda_Y', 'lambda_x', 'meaning', 'mood_tau', 'n_F', 'n_S', 'r_B', 'r_F_rest', 'r_F_work', 'r_S', 'reward_rate', 'rho_BR', 'rho_SH', 'rho_SR', 'stress_base', 'stress_conflict', 'stress_gap', 'stress_help', 'stress_queue', 'stress_unfair', 'tau_e', 'trust_gain', 'trust_loss', 'x0', 'xc']
GROUP=['coordination_cost', 'demand_per_work_hour', 'emotion_negative', 'emotion_positive', 'group_achievement', 'mu_B', 'nu_F', 'support_budget', 'support_strength', 'support_threshold', 'theta', 'transfer_rate', 'transfer_threshold', 'zeta_Q']
@njit(cache=True)
def advance(X,T,C,Cn,K,M,budgets,beta,skill,Kmentor,pv,gv,policy,work,avail,ext,h,load,ug,ms,ug_cap,protect,learning,learn_effort):
        n=X.shape[1]; u=np.full(n,work); R=1-u; dt=h
        x,e,S,F,B,A,Q,V,Y,m,P=X.copy()
        pot=pv[6]/(1+np.exp(np.clip(-pv[23]*(x-pv[50]),-700,700)))
        # Role-adjusted allocation: capacity enters only through its relative utilization.
        if policy==0: score=load.copy()
        elif policy==1: score=load*(pot/pv[6])**gv[10]
        else: score=load*(pot/pv[6])**gv[10]*np.exp(np.clip(-gv[5]*B-gv[6]*F-gv[13]*Q/pv[6],-700,0))
        score*=np.clip(avail,0,1)
        if score.sum()<=0: score=np.zeros(n)
        if protect and ms.sum()>0:
            # Target ratio on new work, relative to mean master's allocation.
            # Availability can lower the target; the cap is never exceeded.
            ms_mean=score[ms].sum()/ms.sum()
            score[ug]=np.minimum(load[ug],ug_cap)*ms_mean*np.clip(avail[ug],0,1)
        if score.sum()<=0: score=np.zeros(n)
        a=score/max(score.sum(),1e-300)
        d=gv[1]*work*a
        # H[i,j]: receiver i, provider j; provider time budget is conserved.
        need=np.maximum(gv[9]-x,0)
        H=gv[8]*need[:,None]*Cn*T*np.clip(x,0,1)[None,:]*work*np.clip(avail,0,1)[None,:]
        H*=np.minimum(1,gv[7]/np.maximum(H.sum(axis=0),1e-12))[None,:]
        hin=H.sum(axis=1); hout=H.sum(axis=0); gh=hin/(pv[3]+hin)
        coord=np.minimum(np.maximum(0,1-hout),np.clip(gv[0]*(Cn*(1-T+K)).sum(axis=1)*work*np.clip(avail,0,1),0,1))
        # Asynchronous guidance: recipient does not lose separate meeting time.
        mentor_out=np.minimum(budgets*u*np.clip(avail,0,1),np.maximum(0,1-hout-coord))* (M.sum(axis=0)>0)
        mentor_in=M@(mentor_out*skill)
        gain=beta*mentor_in/(Kmentor+mentor_in)
        cap=u*e*np.clip(avail,0,1)*np.minimum(pv[6],pot*(1+gain))*np.maximum(0,1-hout-coord-mentor_out)
        # Transfer only to unused processing capacity, avoiding repeated queue shuffling.
        excess=np.maximum(Q-gv[12]*pv[6],0)
        spare=np.maximum(cap-d-Q/h,0)
        if protect: spare[ug]=0
        Z=gv[11]*excess[:,None]*spare[None,:]*work/max(spare.sum(),1e-12)
        for ii in range(n): Z[ii,ii]=0
        Z*=np.minimum(1,Q/np.maximum(dt*Z.sum(axis=1),1e-12))[:,None]
        Z*=np.minimum(1,spare/np.maximum(Z.sum(axis=0),1e-12))[None,:]
        transfer=Z.sum(axis=0)-Z.sum(axis=1)
        w=np.minimum(cap,np.maximum(0,Q/max(h,1e-12)+d+transfer))
        # Work-time budget: unused research time can be spent learning or resting.
        research_budget=u*np.maximum(0,1-hout-coord-mentor_out)*np.clip(avail,0,1)
        research_time=research_budget*np.minimum(1,w/np.maximum(cap,1e-12))
        # If work is queued but effort/capacity is zero, time is still committed to the task.
        research_time=np.where((cap<=1e-12)&(Q/h+d+transfer>1e-12),research_budget,research_time)
        occupied=np.minimum(u,research_time+hout+coord+mentor_out)
        learn_time=np.maximum(0,u-occupied)*learning*np.clip(avail,0,1)
        active=np.minimum(u,occupied+learn_time)
        rest=1-active
        gap=np.maximum(d-w,0); r=(Y+1e-6)/(V+1e-6); unfair=np.maximum(Cn@r-r,0)*(C.sum(axis=1)>0)
        diff=m[None,:]-m[:,None]; E=(Cn*(gv[3]*np.maximum(diff,0)-gv[2]*np.maximum(-diff,0))).sum(axis=1)*work
        e_target=np.clip(pv[18]+pv[20]*(d-w)/pv[6]+pv[21]*(x-pv[49]),0,1)*u
        dx=pv[27]*(pv[49]-x)+pv[9]*A/(pv[2]+A)+pv[13]*gh+pv[11]*E+pv[14]*rest-pv[15]*(S/pv[5])**pv[31]-pv[12]*(F/pv[1])**pv[30]-pv[10]*B/(pv[0]+B)
        ds=ext+active*pv[40]+u*np.clip(avail,0,1)*(pv[42]*gap/pv[6]+pv[44]*Q/(pv[4]*pv[6]+Q)+pv[45]*unfair+pv[41]*(Cn*K).sum(axis=1))+pv[43]*hout-(pv[35]+pv[39]*rest+pv[38]*gh)*S
        df=pv[8]*(research_time*e**pv[22]+hout+coord+mentor_out+learn_effort*learn_time)-(pv[34]*active+pv[33]*rest)*F
        db=pv[7]*np.maximum(F-pv[1],0)+pv[16]*np.maximum(S-pv[5],0)-(pv[32]+pv[37]*rest)*B
        da=pv[19]*pv[28]*w/pv[6]+gv[4]*pv[17]*w.sum()/pv[6].sum()-pv[24]*A
        X[0]=x+h*dx; X[1]=np.clip(e+h*(e_target-e)/pv[46],0,1); X[2]=np.maximum(S+h*ds,0); X[3]=np.maximum(F+h*df,0); X[4]=np.maximum(B+h*db,0); X[5]=np.maximum(A+h*da,0); X[6]=np.maximum(Q+h*(d+transfer-w),0); X[7]=np.maximum(V+h*(research_time*e+hout+mentor_out+coord+learn_effort*learn_time-pv[25]*V),0); X[8]=np.maximum(Y+h*(pv[36]*w/pv[6]-pv[26]*Y),0); X[9]=m+h*(np.tanh(x)-m)/pv[29]; X[10]=P+h*w
        T[:]=np.clip(T+h*(pv[47][:,None]*H*(1-T)-pv[48][:,None]*K*Cn*T*work),0,1)
        for ii in range(n): T[ii,ii]=0
        return w,d,mentor_out,gain,pot,a,mentor_in,hin,hout,transfer,research_time,learn_time,rest,Z.sum(axis=0)
