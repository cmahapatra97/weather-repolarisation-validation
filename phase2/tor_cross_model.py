"""Cross-model experiment with the official ToR-ORd-dynCl (2020) endocardial CellML.
The ported environmental coupling is an assumption, not part of the published model.
Cross-model results are reported as sensitivity to model family, not clinical validation.
"""
from pathlib import Path
import numpy as np,pandas as pd,json,time
from scipy.integrate import solve_ivp
from tor_rhs import rhs
root=Path(__file__).resolve().parent
try:
    from numba import njit
    rhs=njit(cache=True)(rhs)
except ImportError:
    pass
def beat(p,s,record=False,method='LSODA',rtol=1e-7,atol=1e-9):
    bcl=p[2];s=s.copy();out=[]
    for a,b,stim in [(0,1,-53),(1,bcl,0)]:
        z=p.copy();z[12]=stim
        evaltimes=np.linspace(a,b,int(np.ceil((b-a)/.05))+1) if record else None
        sol=solve_ivp(lambda t,y:rhs(t,y,z),(a,b),s,method=method,rtol=rtol,atol=atol,t_eval=evaltimes,max_step=5.)
        if not sol.success or not np.all(np.isfinite(sol.y[:,-1])):raise RuntimeError(sol.message)
        s=sol.y[:,-1]
        if record:
            out.append((sol.t,sol.y[0]))
    if record:
        t=np.r_[out[0][0],out[1][0][1:]];v=np.r_[out[0][1],out[1][1][1:]]
        rest=v[0];vel=np.gradient(v,t);up=t[np.argmax(vel[:int(8/.05)])];peak=v[t<120].max();amp=peak-rest
        thr=peak-.9*amp;k=np.where((t>up)&(v>thr))[0];apd=float(t[k[-1]]-up) if len(k) else np.nan
        if len(k) and k[-1]+1<len(t):
            j=k[-1];apd=float(t[j]+(t[j+1]-t[j])*(v[j]-thr)/(v[j]-v[j+1])-up)
        ead=False;m=1e9
        for vk in v[t>=up+100]:
            if vk<m:m=vk
            elif vk-m>=3 and m>rest+10:ead=True
        return s,dict(apd90_ms=apd,rest_mV=rest,peak_mV=peak,dvmax_mV_ms=vel.max(),EAD=int(ead),fail=int(v[-1]>-60 or amp<60),last_V=v[-1]),t,v
    return s
def params(dt=0,ros=0,ported=True,hr=True,gkr=1,ct=0):
    # Native model T changes; optional ported Q10 multipliers on selected channel gate derivatives and base conductances.
    bcl=60000/(60+8.5*dt) if hr else 1000
    gq=1.4**(dt/10) if ported else 1
    q=[x**(dt/10) if ported else 1 for x in [2,2.2,3,3,3]]
    return np.array([310+dt,ct,bcl,gkr,1+3*ros,1+.4*ros,gq,*q,0],float)
if __name__=='__main__':
    state=np.load(root/'tor_state_initial.npy')
    # Model-provided endocardial initial state; initialise 60 beats under baseline.
    p=params();print('starting ToR baseline',flush=True)
    for i in range(59):state=beat(p,state)
    state,base,t,v=beat(p,state,True);np.save(root/'tor_baseline_state.npy',state)
    np.savez(root/'tor_baseline_trace.npz',t=t,v=v);print('baseline',base,flush=True)
    cases=[('base',params()),('heat_native_fixed',params(1,0,ported=False,hr=False)),('heat_native_hr',params(1,.15,ported=False)),('heat_ported',params(1,.15)),('pm10_ported',params(0,.035)),('joint_ported',params(1,.185)),('IKr_block_65pct',params(gkr=.35)),('stress_heat',params(2.5,0)),('stress_poll',params(0,1.5)),('stress_joint',params(2.5,1.5))]
    rows=[]
    for name,p in cases:
        start=time.perf_counter();ss=state.copy();prev=None
        for beat_idx in range(60):
            if beat_idx in [19,59]:
                ss,m,t,v=beat(p,ss,True)
                rows.append({'case':name,'beat':beat_idx+1,'dT_K':p[0]-310,'BCL_ms':p[2],'gKr_multiplier':p[3],'gNaL_multiplier':p[4],'gCaL_multiplier':p[5],**m,'elapsed_s':time.perf_counter()-start})
                pd.DataFrame(rows).to_csv(root/'tor_cross_model.csv',index=False)
                np.savez(root/('tor_trace_'+name+'_'+str(beat_idx+1)+'.npz'),t=t,v=v)
                print(name,beat_idx+1,m['apd90_ms'],m['EAD'],m['fail'],flush=True)
            else:ss=beat(p,ss)
    print('ToR cross-model scenarios complete',flush=True)
