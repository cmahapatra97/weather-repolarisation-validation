"""Adaptive stiff integration verification on the regenerated, identical model equations.
Use SciPy BDF and Radau, not CVODE. Restart at stimulus discontinuities.
"""
from sim_runner import *
from tp06_rhs import derive,rhs
from scipy.integrate import solve_ivp
import pandas as pd
def metrics(v,t,dt):
    bcl=t[-1];i10=int(round(10/dt));iend=len(v)-1
    rest=v[i10-1];inds=np.arange(i10,min(i10+int(6/dt),iend))
    up=inds[np.argmax((v[inds+1]-v[inds-1])/(2*dt))]
    dmax=(v[up+1]-v[up-1])/(2*dt)
    pk_i=i10+np.argmax(v[i10:i10+int(120/dt)]);peak=v[pk_i];amp=peak-rest
    apds=[]
    for q in [.9,.5,.3]:
        thr=peak-q*amp;k=iend
        while k>pk_i and v[k]<=thr:k-=1
        apds.append((k-up)*dt)
    ead=False;m=1e9
    for z in v[up+int(100/dt):]:
        if z<m:m=z
        elif z-m>=3 and m>rest+10:ead=True
    return np.array([*apds,rest,peak,dmax,int(ead),int(v[-1]>-60 or amp<60)])
def adaptive(inp,s0,method,rtol,atol,pulse_end=11.0,dt_eval=.005):
    p=derive(inp);bcl=inp[10];n=round(bcl/dt_eval);dt=bcl/n;t=np.arange(1,n+1)*dt
    v=np.empty(n);state=s0.copy();nfev=0
    start=time.perf_counter()
    for a,b,stim in [(0,10,0),(10,pulse_end,-52),(pulse_end,bcl,0)]:
        sol=solve_ivp(lambda t,s:rhs(t,s,p,stim),(a,b),state,method=method,rtol=rtol,atol=atol,dense_output=True,max_step=4)
        if not sol.success:raise RuntimeError(sol.message)
        subset=(t>a)&(t<=b+1e-10);v[subset]=sol.sol(t[subset])[17]
        state=sol.y[:,-1];nfev+=sol.nfev
    return metrics(v,t,dt),state,time.perf_counter()-start,nfev
if __name__=='__main__':
    state=np.load(root/'state_M_regenerated.npy')
    x=np.tile(nom,(5,1));x[:,8]=[0,1,0,0,2.5];x[:,9]=[0,.15,.035,0,1.5];x[:,10]=60000/(60+8.5*x[:,8]);x[3,0]=.35
    # All cases conditioned by same 60-beat protocol first; independent solvers start from same last state.
    o,s,t=run(x,state,60,.04,'adaptive_conditioned')
    rows=[]
    names=['nominal','heat','pm10','65pct_IKr_block','stress']
    for i,name in enumerate(names):
        for dt in [.04,.02,.01,.005]:
            oo,ss,t=run(x[i],s[i],1,dt,'verify_fixed_'+str(i)+'_'+str(dt))
            v=oo[0,[0,1,2,3,4,5,10,12]]
            rows.append([name,'fixed_RL_Euler',dt,np.nan,np.nan,*v,t,np.nan])
        for method,rtol in [('BDF',1e-6),('BDF',1e-8),('Radau',1e-7)]:
            v,ss,t,nfev=adaptive(x[i],s[i],method,rtol,rtol*1e-2)
            rows.append([name,method,.005,rtol,rtol*1e-2,*v,t,nfev]);print(name,method,rtol,'APD90',v[0],'dVdt',v[5],flush=True)
        pd.DataFrame(rows,columns=['case','method','sample_dt_ms','rtol','atol','APD90','APD50','APD30','rest','peak','dVdt','ead','fail','wall_s','nfev']).to_csv(root/'adaptive_verification.csv',index=False)
