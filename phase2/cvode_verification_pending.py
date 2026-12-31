"""Requires installed, verified scikit-sundae (CVODE). No substitute silently used.
This script must be run before claiming CVODE verification.
"""
from sim_runner import *
from tp06_rhs import derive,rhs
from adaptive_verification import metrics
import pandas as pd
try:
    from sksundae.cvode import CVODE
except ImportError as e:
    raise SystemExit('CVODE unavailable: install scikit-sundae from PyPI, then rerun. No CVODE outputs were generated.') from e
def cvode(inp,s0,rtol=1e-8,atol=1e-10):
    p=derive(inp);bcl=inp[10];n=round(bcl/.005);dt=bcl/n;tt=np.arange(1,n+1)*dt
    v=np.empty(n);state=s0.copy();start=time.perf_counter()
    for a,b,stim in [(0,10,0),(10,11,-52),(11,bcl,0)]:
        def f(t,y,ydot):ydot[:]=rhs(t,y,p,stim)
        inds=(tt>a)&(tt<=b+1e-10)
        ts=np.unique(np.r_[a,tt[inds],b]);sol=CVODE(f,rtol=rtol,atol=atol).solve(ts,state)
        if not sol.success:raise RuntimeError(sol.message)
        state=sol.y[-1];v[inds]=np.interp(tt[inds],sol.t,sol.y[:,17])
    return metrics(v,tt,dt),time.perf_counter()-start
if __name__=='__main__':
    state=np.load(root/'state_M_regenerated.npy')
    x=np.tile(nom,(5,1));x[:,8]=[0,1,0,0,2.5];x[:,9]=[0,.15,.035,0,1.5];x[:,10]=60000/(60+8.5*x[:,8]);x[3,0]=.35
    o,s,t=run(x,state,60,.04,'cvode_conditioned')
    rows=[]
    for i,name in enumerate(['nominal','heat','pm10','65pct_IKr_block','stress']):
        for rtol in [1e-6,1e-8]:
            v,t=cvode(x[i],s[i],rtol,rtol*1e-2);rows.append([name,rtol,*v,t])
    pd.DataFrame(rows,columns=['case','rtol','APD90','APD50','APD30','rest','peak','dVdt','ead','fail','wall_s']).to_csv(root/'cvode_verified.csv',index=False)
