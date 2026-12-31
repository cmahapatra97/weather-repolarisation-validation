from pathlib import Path
import sys,numpy as np,pandas as pd,time
root=Path(__file__).resolve().parent;sys.path.insert(0,str(root.parent/'phase2'))
from tor_cross_model import beat,params
base=np.load(root.parent/'phase2/tor_baseline_state.npy')
d=pd.read_csv(root/'dofetilide_ex_vivo_targets.csv')
def sim(gkr):
    p=params(gkr=gkr);s=base.copy()
    for i in range(59):s=beat(p,s)
    s,m,t,v=beat(p,s,True);return m
m=sim(1);print('baseline',m,flush=True)
rows=[]
for _,r in d.iterrows():
    z=sim(1-r.IKr_block);row=r.to_dict();row.update(model='ToR-dynCl endo',baseline_ms=m['apd90_ms'],sim_APD90_ms=z['apd90_ms'],sim_delta_ms=z['apd90_ms']-m['apd90_ms'],EAD=z['EAD'],fail=z['fail'])
    rows.append(row);pd.DataFrame(rows).to_csv(root/'drug_tor_dose_response.csv',index=False);print(row,flush=True)
