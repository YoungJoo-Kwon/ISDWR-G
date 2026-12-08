"""Experimental stress dynamics; not calibrated to RELAX."""
import numpy as np
from numba import njit

@njit(cache=True)
def stress_step(S,M,J,Qoff,ext,rest,support,r,rr,rh,dt,gain,tau,rest_scale,carry):
    # Memory is a filtered forcing (stress units/hour), not a second stress score.
    # Use previous memory in S update; exact relaxation of each frozen forcing.
    target=J+carry*Qoff
    a=-np.expm1(-dt/tau)
    newM=M+a*(target-M)
    drive=ext+gain*J+(1-gain)*M
    decay=r+rest_scale*rr*rest+rh*support
    if decay>1e-12:
        newS=S+(-np.expm1(-decay*dt))*(drive/decay-S)
    else:
        newS=S+dt*drive
    return max(0.,newS),max(0.,newM)
