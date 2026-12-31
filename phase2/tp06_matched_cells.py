from sim_runner import *
import pandas as pd
state=np.load(root/'state_M_regenerated.npy')
rows=[]
for ct in [1,2]:
    base=nom.copy();base[11]=ct
    if ct==1:s0=state
    else:
        oo,ss,t=run(base,state,200,.04,'tp06_endo_condition');s0=ss[0]
    for design in ['full','partial_matched']:
        cond=[('base',0,0),('heat_only_ported',1,0),('heat_plus_ROS',1,.15),('pm10',0,.035),('joint',1,.185)]
        x=np.tile(base,(5,1))
        if design=='partial_matched':x[:,19:21]=1.;x[:,23]=0.
        for i,(_,d,r) in enumerate(cond):x[i,8]=d;x[i,9]=r;x[i,10]=60000/(60+8.5*d)
        o,s,t=run(x,s0,60,.04,f'tp06_matched_{ct}_{design}')
        for i,(name,d,r) in enumerate(cond): rows.append({'celltype':ct,'design':design,'case':name,'beat':60,'apd90_ms':o[i,0],'EAD':o[i,10],'failure':o[i,12]})
pd.DataFrame(rows).to_csv(root/'tp06_matched_cells.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False),flush=True)
