"""Selected real-input cross-family probes, no clinical validation.

Selection fixed by environmental inputs only: median and maximum temperature
offset in May, and median and maximum PM2.5 in November. Compare four paired
pathways, TP06 archive vs ToR mid at default and previously gain-matched common
port, and ToR endo at default. Each condition is reset, fixed 60-beat horizon.
"""
import argparse, hashlib, json, os, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

def init(root):
    global RHS
    raw=(Path(root)/'phase2/tor_rhs.py').read_text();needle='v_SERCA_Jleak=((0.0048825*v_intracellular_ions_cansr)/15.0)';assert raw.count(needle)==1
    ns={};exec(raw.replace(needle,needle+'*p[13]'),ns);orig=ns['rhs']
    try:
        from numba import njit
        RHS=njit(cache=False)(orig);RHS(0.,np.load(Path(root)/'phase2/tor_baseline_state.npy'),parameters(0,0,0,1))
    except ImportError:
        RHS=lambda t,y,p:orig(t,y.tolist(),p.tolist())

def parameters(t,r,ct,gain):
    q=[x**(t/10) for x in [2,2.2,3,3,3]]
    return np.array([310+t,ct,60000/(60+8.5*t),1,1+3*gain*r,1+.4*gain*r,1.4**(t/10),*q,0,1+2*gain*r],float)

def beat(p,s,record=False):
    out=[]
    for a,b,stim in [(0.,1.,-53.),(1.,p[2],0.)]:
        q=p.copy();q[12]=stim; ts=np.linspace(a,b,int(np.ceil((b-a)/.05))+1) if record else None
        sol=solve_ivp(lambda t,y:RHS(t,y,q),(a,b),s,method='LSODA',rtol=1e-7,atol=1e-9,max_step=5.,t_eval=ts)
        if not sol.success or not np.isfinite(sol.y[:,-1]).all():raise RuntimeError(sol.message)
        s=sol.y[:,-1]
        if record:out.append((sol.t,sol.y[0]))
    if not record:return s,None
    t=np.r_[out[0][0],out[1][0][1:]];v=np.r_[out[0][1],out[1][1][1:]];rest=v[0];vel=np.gradient(v,t);up=t[np.argmax(vel[t<8])];peak=v[t<120].max();amp=peak-rest;apd=[]
    for frac in (.9,.5):
        thr=peak-frac*amp;k=np.flatnonzero((t>up)&(v>thr));i=k[-1] if len(k) else -1
        apd.append(float(t[i]+(t[i+1]-t[i])*(v[i]-thr)/(v[i]-v[i+1])-up) if 0<=i<len(t)-1 else float('nan'))
    ead=0;m=np.inf
    for x in v[t>=up+100]:
        if x<m:m=x
        elif x-m>=3 and m>rest+10:ead=1
    return s,dict(APD90_ms=apd[0],APD50_ms=apd[1],EAD=ead,legacy_failure=int(v[-1]>-60 or amp<60),Vrest_mV=float(rest))

def job(j):
    root,ct,gain,t,r=j;state=np.load(Path(root)/'phase2'/('tor_mid_conditioned_state.npy' if ct==2 else 'tor_baseline_state.npy'));p=parameters(t,r,ct,gain);rows=[]
    for b in range(1,61):
        state,m=beat(p,state,b in (20,60))
        if m is not None:rows.append(dict(celltype=ct,gain=gain,dT_C=t,ROS=r,beat=b,**m))
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--tree',required=True);p.add_argument('--out',required=True);p.add_argument('--workers',type=int,default=2);a=p.parse_args();R=Path(a.tree).resolve();O=Path(a.out);O.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(R/'revision/numerics/direct_all_2688_pathways.csv');h=df[df.pathway=='joint'];sel=[]
    for ep,col in [('pre_monsoon_heat','dT_C'),('november_smog','PM25_ug_m3')]:
        k=h[h.episode==ep].sort_values([col,'time_utc']);
        for label,row in [('median',k.iloc[len(k)//2]),('maximum',k.iloc[-1])]:sel.append(dict(episode=ep,selection=label,time_utc=row.time_utc,environmental_selector=col))
    loc=pd.DataFrame(sel);selected=df.merge(loc,on=['episode','time_utc']);assert len(selected)==16;selected.to_csv(O/'selected_inputs.csv',index=False)
    ks=selected[['dT_C','ROS']].drop_duplicates().itertuples(index=False,name=None);keys=list(ks)
    configurations=[(2,1.),(2,.305057),(0,1.)];jobs=[(str(R),ct,gain,float(t),float(r)) for ct,gain in configurations for t,r in keys];rows=[];t0=time.perf_counter()
    if a.workers==1:
        init(R);result=map(job,jobs)
        for q in result:rows.extend(q);print(json.dumps(q),flush=True);pd.DataFrame(rows).to_csv(O/'tor_selected_raw.csv',index=False)
    else:
        with ProcessPoolExecutor(a.workers,initializer=init,initargs=(R,)) as ex:
            for q in ex.map(job,jobs):rows.extend(q);print(json.dumps(q),flush=True);pd.DataFrame(rows).to_csv(O/'tor_selected_raw.csv',index=False)
    z=pd.DataFrame(rows);final=z[z.beat==60];merge=selected.merge(final,on=['dT_C','ROS'],suffixes=('_TP06','_ToR'),validate='many_to_many');assert len(merge)==48
    out=[]
    for (ep,selection,ct,gain),g in merge.groupby(['episode','selection','celltype','gain']):
        tab=g.set_index('pathway');assert len(tab)==4
        for family,col in [('TP06','APD90_ms_TP06'),('ToR','APD90_ms_ToR')]:
            b,hh,pm,jj=[float(tab.loc[i,col]) for i in ('baseline','heat_only','PM_only','joint')]
            out.append(dict(episode=ep,selection=selection,celltype_ToR=ct,gain_ToR=gain,model=family,baseline=b,heat=hh-b,PM=pm-b,joint=jj-b,interaction=jj-hh-pm+b))
    merge.to_csv(O/'tor_selected_pathways.csv',index=False);pd.DataFrame(out).to_csv(O/'tor_selected_contrasts.csv',index=False)
    meta={'selected_hour_count':len(sel),'unique_drives':len(keys),'configurations':configurations,'n_toR_simulations':len(jobs),'elapsed_s':time.perf_counter()-t0,'scope':'Selected real-input fixed 60-beat independently initialized scenarios; gain=0.305057 is earlier unitless APD50 anchor, not a dose calibration. Different native cell type and model mechanisms preclude attributing differences solely to structure. No ToR replay/cohort validation.'}
    (O/'tor_meta.json').write_text(json.dumps(meta,indent=2));print('TOR_META',json.dumps(meta),flush=True)
    print('TOR_CONTRASTS\n'+(O/'tor_selected_contrasts.csv').read_text(),flush=True)
    for f in sorted(O.glob('*')):print('SHA256',hashlib.sha256(f.read_bytes()).hexdigest(),f.name,flush=True)
if __name__=='__main__':main()

