from sim_runner import *
import pandas as pd
x=np.tile(nom,(3,1));x[:,0]=[1,.35,17/67]
s0=np.load(root/'state_M_regenerated.npy')
o,s,t=run(x,s0,60,.04,'drug_control_tp06')
out=pd.DataFrame({'remaining_IKr':x[:,0],'APD90_ms':o[:,0],'change_ms':o[:,0]-o[0,0],'change_pct':100*(o[:,0]/o[0,0]-1),'EAD':o[:,10],'failure':o[:,12]});out.to_csv(root/'drug_control_tp06.csv',index=False);print(out,flush=True)
