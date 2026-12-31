from tor_cross_model import *
rows=[]
for ct in [0,2]:
    if ct==0:
        baseline=np.load(root/'tor_baseline_state.npy')
    else:
        baseline=np.load(root/'tor_state_initial.npy');p=params(ct=ct)
        # The published endocardial initial vector is not a midmyocardial steady state.
        for i in range(199):baseline=beat(p,baseline)
        baseline,m,t,v=beat(p,baseline,True);np.save(root/'tor_mid_conditioned_state.npy',baseline);print('mid baseline after 200 beats',m,flush=True)
    cases=[('base',params(ct=ct)),('heat_only_ported',params(1,0,ct=ct)),('heat_plus_ROS',params(1,.15,ct=ct)),('pm10',params(0,.035,ct=ct)),('joint',params(1,.185,ct=ct))]
    for name,p in cases:
        s=baseline.copy()
        for i in range(60):
            if i in [19,59]:
                s,m,t,v=beat(p,s,True);rows.append({'celltype':ct,'case':name,'beat':i+1,**m});pd.DataFrame(rows).to_csv(root/'tor_matched_cells.csv',index=False);print(ct,name,i+1,m['apd90_ms'],m['EAD'],m['fail'],flush=True)
            else:s=beat(p,s)
