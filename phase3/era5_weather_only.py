"""Replay actual ERA5 meteorology via the explicitly hypothetical zero-pollutant pathway."""
from pathlib import Path
import sys
import numpy as np,pandas as pd
from scipy.stats import t
root=Path(__file__).resolve().parent; sys.path[:0]=[str(root.parent),str(root.parent/'original/code'),str(root.parent/'phase2')]
from scen import exposure
from run_revision import design,predictors
from sim_runner import nom,run
tr=design('train'); ok=tr[2]; model=predictors()['quadratic_ridge']; model.fit(tr[0][ok],tr[1][ok]); low=tr[0][ok].min(0); high=tr[0][ok].max(0)
rows=[]; selections=[]; summary=[]
for path in sorted(root.glob('*_ERA5_hourly.csv')):
 d=pd.read_csv(path); T=d.T_C.to_numpy(); Td=d.Td_C.to_numpy(); RH=np.clip(100*np.exp(17.27*Td/(237.7+Td)-17.27*T/(237.7+T)),0,100); ws=d.wind_kmh.to_numpy()/3.6
 env=dict(T=T,RH=RH,ws=ws,PM=np.zeros(len(d)),O3=np.zeros(len(d)))
 delta,ros,AT=exposure(env); X=np.column_stack([np.zeros((len(d),4)),delta,np.log1p(ros)]); support=np.all((X>=low)&(X<=high),axis=1)
 X0=X.copy(); X0[:,5]=0; apd=np.exp(model.predict(X)); apd0=np.exp(model.predict(X0));
 d=d.assign(RH_pct=RH,wind_ms=ws,AT_C=AT,proxy_dT_C=delta,heat_only_ROS=ros,APD_heat_pathway_ms=apd,APD_direct_heat_proxy_ms=apd0,in_marginal_training_box=support); rows.append(d)
 sidx=np.unique([np.argmin(abs(delta-np.quantile(delta,q))) for q in [0,.1,.25,.5,.75,.9,1]])
 for k in sidx: selections.append(dict(episode=d.episode.iloc[0],time_utc=d.time_utc.iloc[k],proxy_dT_C=delta[k],heat_only_ROS=ros[k],emulated_APD_ms=apd[k],in_marginal_training_box=bool(support[k])))
 summary.append(dict(episode=d.episode.iloc[0],hours=len(d),mean_T_C=T.mean(),min_T_C=T.min(),max_T_C=T.max(),max_AT_C=AT.max(),hours_AT_gt33=(AT>33).sum(),max_proxy_dT_C=delta.max(),hours_in_box=support.sum(),APD_min_ms=apd[support].min() if support.any() else np.nan,APD_max_ms=apd[support].max() if support.any() else np.nan))
pd.concat(rows).to_csv(root/'era5_weather_only_replay.csv',index=False); pd.DataFrame(summary).to_csv(root/'era5_weather_only_summary.csv',index=False)
d=pd.DataFrame(selections); x=np.tile(nom,(len(d),1)); x[:,8]=d.proxy_dT_C;x[:,9]=d.heat_only_ROS;x[:,10]=60000/(60+8.5*x[:,8]);s0=np.load(root.parent/'phase2/state_M_regenerated.npy');o,_,_=run(x,s0,60,.04,'phase3_era5');d['direct_APD_ms']=o[:,0];d['EAD']=o[:,10];d['failure']=o[:,12];d.to_csv(root/'era5_weather_only_direct.csv',index=False)
print(pd.DataFrame(summary).to_string(index=False));print('Direct replay',len(d),'MAE',np.mean(abs(d.emulated_APD_ms-d.direct_APD_ms)))
