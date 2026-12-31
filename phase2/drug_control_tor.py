from tor_cross_model import *
base=np.load(root/'tor_baseline_state.npy');p=params(gkr=17/67)
s=base.copy()
for i in range(59):s=beat(p,s)
s,m,t,v=beat(p,s,True)
pd.DataFrame([{'remaining_IKr':17/67,**m}]).to_csv(root/'drug_control_tor.csv',index=False);print(m,flush=True)
