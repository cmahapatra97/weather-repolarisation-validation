import sys,json,time
from pathlib import Path
import numpy as np,pandas as pd
root=Path(__file__).resolve().parent;sys.path.insert(0,str(root.parent/'phase2'))
from cvode_verification_pending import cvode
from sim_runner import nom,run
z=np.load(root.parent/'original/results/train.npz');out=z['out'];sel=np.array([297,461,2380,3350,3701,389,154])
near=np.where((out[:,10]==0)&(out[:,12]==0))[0];sel=np.r_[sel,near[np.argsort(abs(out[near,0]-500))[:3]]]
x=np.tile(nom,(len(sel),1));x[:,[0,1,3,6,7]]=z['th'][sel];x[:,8]=z['dT'][sel];x[:,9]=z['ros'][sel];x[:,10]=60000/(60+8.5*x[:,8])
s0=np.load(root.parent/'phase2/state_M_regenerated.npy');o,s,t=run(x,s0,60,.04,'cvode_selected_cond')
rows=[]
for i,j in enumerate(sel):
    try:
        v,t=cvode(x[i],s[i]);rows.append([int(j),*v,t,'ok'])
    except Exception as e:rows.append([int(j),*([np.nan]*9),str(e)])
    print(int(j),rows[-1][1],rows[-1][-1],flush=True)
pd.DataFrame(rows,columns=['archive_index','APD90','APD50','APD30','rest','peak','dVdt','ead','fail','wall_s','status']).to_csv(root/'cvode_selected.csv',index=False)
a=pd.read_csv(root.parent/'phase2/adaptive_selected.csv');b=a[a.method=='BDF'][['archive_index','APD90','ead','fail']]
d=pd.read_csv(root/'cvode_selected.csv').merge(b,on='archive_index',suffixes=('_CVODE','_BDF'))
print(d.to_string(index=False));d.to_csv(root/'cvode_selected_vs_bdf.csv',index=False)
