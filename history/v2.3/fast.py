import numpy as np
from numba import njit
PARAMS=['B_c', 'F_c', 'K_A', 'K_H', 'Q_c', 'S_c', 'Wmax', 'a_B', 'a_F', 'alpha_A', 'alpha_B', 'alpha_E', 'alpha_F', 'alpha_H', 'alpha_R', 'alpha_S', 'b_B', 'belonging', 'e0', 'eta_A', 'eta_d', 'eta_m', 'gamma', 'k', 'lambda_A', 'lambda_V', 'lambda_Y', 'lambda_x', 'meaning', 'mood_tau', 'n_F', 'n_S', 'r_B', 'r_F_rest', 'r_F_work', 'r_S', 'reward_rate', 'rho_BR', 'rho_SH', 'rho_SR', 'stress_base', 'stress_conflict', 'stress_gap', 'stress_help', 'stress_queue', 'stress_unfair', 'tau_e', 'trust_gain', 'trust_loss', 'x0', 'xc']
GROUP=['coordination_cost', 'demand_per_work_hour', 'emotion_negative', 'emotion_positive', 'group_achievement', 'mu_B', 'nu_F', 'support_budget', 'support_strength', 'support_threshold', 'theta', 'transfer_rate', 'transfer_threshold', 'zeta_Q']
@njit(cache=True)
def advance(X,T,C,Cn,K,M,budgets,beta,skill,Kmentor,pv,gv,policy,work,avail,ext,h):
        n=X.shape[1]; u=np.full(n,work); R=1-u; dt=h
        x,e,S,F,B,A,Q,V,Y,m,P=X.copy()
        pot=pv[6]/(1+np.exp(np.clip(-pv[23]*(x-pv[50]),-700,700)))
        if policy==0: score=np.ones(n)
        elif policy==1: score=pot**gv[10]
        else: score=pot**gv[10]*np.exp(np.clip(-gv[5]*B-gv[6]*F-gv[13]*Q/pv[6],-700,0))
        score*=np.clip(avail,0,1); a=score/score.sum() if score.sum()>0 else np.ones(n)/n
        d=gv[1]*work*a
        # H[i,j]: receiver i, provider j; provider time budget is conserved.
        need=np.maximum(gv[9]-x,0)
        H=gv[8]*need[:,None]*Cn*T*np.clip(x,0,1)[None,:]*work
        H*=np.minimum(1,gv[7]/np.maximum(H.sum(axis=0),1e-12))[None,:]
        hin=H.sum(axis=1); hout=H.sum(axis=0); gh=hin/(pv[3]+hin)
        coord=np.clip(gv[0]*(Cn*(1-T+K)).sum(axis=1)*work,0,1)
        # Transfer rates Z[donor,recipient]; limit outflow to available queue.
        excess=np.maximum(Q-gv[12]*pv[6],0); Z=gv[11]*excess[:,None]*a[None,:]*work
        
        for ii in range(n): Z[ii,ii]=0
        Z*=np.minimum(1,Q/np.maximum(dt*Z.sum(axis=1),1e-12))[:,None]
        transfer=Z.sum(axis=0)-Z.sum(axis=1)
        
        # Asynchronous guidance: recipient does not lose separate meeting time.
        mentor_out=np.minimum(budgets*u*np.clip(avail,0,1),np.maximum(0,1-hout-coord))* (M.sum(axis=0)>0)
        mentor_in=M@(mentor_out*skill)
        gain=beta*mentor_in/(Kmentor+mentor_in)
        cap=u*e*np.clip(avail,0,1)*np.minimum(pv[6],pot*(1+gain))*np.maximum(0,1-hout-coord-mentor_out)
        w=np.minimum(cap,np.maximum(0,Q/max(h,1e-12)+d+transfer))
        gap=np.maximum(d-w,0); r=(Y+1e-6)/(V+1e-6); unfair=np.maximum(Cn@r-r,0)*(C.sum(axis=1)>0)
        diff=m[None,:]-m[:,None]; E=(Cn*(gv[3]*np.maximum(diff,0)-gv[2]*np.maximum(-diff,0))).sum(axis=1)*work
        e_target=np.clip(pv[18]+pv[20]*(d-w)/pv[6]+pv[21]*(x-pv[49]),0,1)*u
        dx=pv[27]*(pv[49]-x)+pv[9]*A/(pv[2]+A)+pv[13]*gh+pv[11]*E+pv[14]*R-pv[15]*(S/pv[5])**pv[31]-pv[12]*(F/pv[1])**pv[30]-pv[10]*B/(pv[0]+B)
        ds=ext+u*(pv[40]+pv[42]*gap/pv[6]+pv[44]*Q/(pv[4]*pv[6]+Q)+pv[45]*unfair+pv[41]*(Cn*K).sum(axis=1))+pv[43]*hout-(pv[35]+pv[39]*R+pv[38]*gh)*S
        df=pv[8]*u*(e**pv[22]+hout)-(pv[34]*u+pv[33]*R)*F
        db=pv[7]*np.maximum(F-pv[1],0)+pv[16]*np.maximum(S-pv[5],0)-(pv[32]+pv[37]*R)*B
        da=pv[19]*pv[28]*w/pv[6]+gv[4]*pv[17]*w.sum()/pv[6].sum()-pv[24]*A
        X[0]=x+h*dx; X[1]=np.clip(e+h*(e_target-e)/pv[46],0,1); X[2]=np.maximum(S+h*ds,0); X[3]=np.maximum(F+h*df,0); X[4]=np.maximum(B+h*db,0); X[5]=np.maximum(A+h*da,0); X[6]=np.maximum(Q+h*(d+transfer-w),0); X[7]=np.maximum(V+h*(u*e+hout-pv[25]*V),0); X[8]=np.maximum(Y+h*(pv[36]*w/pv[6]-pv[26]*Y),0); X[9]=m+h*(np.tanh(x)-m)/pv[29]; X[10]=P+h*w
        T[:]=np.clip(T+h*(pv[47][:,None]*H*(1-T)-pv[48][:,None]*K*Cn*T*work),0,1)
        for ii in range(n): T[ii,ii]=0
        return w,d,mentor_out,gain,pot,a,mentor_in,hin,hout,transfer
