"""Independent adult human trabecular benchmark, nominal concentrations and two published block mappings."""
from pathlib import Path
import sys
import numpy as np,pandas as pd
root=Path(__file__).resolve().parent;sys.path.insert(0,str(root.parent/'phase2'))
from sim_runner import nom,run
d=pd.read_csv(root/'dofetilide_ex_vivo_targets.csv')
state=np.load(root.parent/'phase2/state_M_regenerated.npy');base=nom.copy();base[11]=2
o,s,t=run(base,state,200,.04,'phase3_drug_endo_condition')
x=np.tile(base,(len(d)+1,1));x[1:,0]=1-d.IKr_block.to_numpy()
o,s,t=run(x,s[0],60,.04,'phase3_drug_endo')
d['model']='TP06 endo';d['baseline_ms']=o[0,0];d['sim_APD90_ms']=o[1:,0];d['sim_delta_ms']=o[1:,0]-o[0,0];d['EAD']=o[1:,10];d['fail']=o[1:,12]
d.to_csv(root/'drug_tp06_dose_response.csv',index=False);print(d.to_string(index=False),flush=True)
