from pathlib import Path
import pandas as pd,numpy as np,matplotlib.pyplot as plt
from scipy.stats import t
root=Path(__file__).resolve().parent; out=root.parent/'figures_new'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
a=pd.read_csv(root/'dofetilide_ex_vivo_targets.csv');d=a[a.assay=='CiPA'];ci=t.ppf(.975,d.n-1)*d.SEM_ms
fig,ax=plt.subplots(figsize=(6.6,4.1),layout='constrained');ax.errorbar(d.dose_nM,d.APD_delta_ms,yerr=ci,fmt='o-',color='black',capsize=3,label='Human trabeculae (mean, approx. 95% CI)')
rows=[]
for file,c in [('drug_tp06_dose_response.csv','#b45c33'),('drug_tor_dose_response.csv','#246581')]:
 x=pd.read_csv(root/file)
 for assay,ls in [('CiPA','-'),('Pharm','--')]:
  q=x[x.assay==assay];ax.plot(q.dose_nM,q.sim_delta_ms,ls,marker='s',color=c,label=f'{q.model.iloc[0]}, {assay}');z=q.merge(d[['dose_nM','APD_delta_ms','n','SEM_ms']],on='dose_nM',suffixes=('','_target')); ci=t.ppf(.975,z.n-1)*z.SEM_ms;rows.append(dict(model=q.model.iloc[0],assay=assay,RMSE_ms=np.sqrt(np.mean((q.sim_delta_ms-q.APD_delta_ms)**2)),MAE_ms=np.mean(abs(q.sim_delta_ms-q.APD_delta_ms)),within_approx_CI=int(np.sum(abs(z.sim_delta_ms-z.APD_delta_ms)<=ci))))
ax.set_xscale('log');ax.set(xlabel='Dofetilide concentration (nM)',ylabel='Change in APD90 (ms)');ax.legend(fontsize=8,loc='upper left');pd.DataFrame(rows).to_csv(root/'drug_control_summary.csv',index=False)
for ext in ('pdf','svg','png'):fig.savefig(out/f'fig9_dose_response.{ext}',dpi=240)
plt.close(fig)
d=pd.read_csv(root/'era5_weather_only_replay.csv');v=pd.read_csv(root/'era5_weather_only_direct.csv');fig,axs=plt.subplots(3,2,figsize=(9,6.6),sharex='col',layout='constrained')
for j,(name,label) in enumerate([('pre_monsoon_heat','20 May–2 June 2024'),('november_smog','10–23 November 2024')]):
 q=d[d.episode==name].copy();tm=pd.to_datetime(q.time_utc);zz=v[v.episode==name];axs[0,j].plot(tm,q.T_C,label='ERA5 ambient',color='#b45c33');axs[0,j].plot(tm,q.AT_C,label='Apparent',color='#246581',alpha=.75);axs[0,j].axhline(33,color='gray',ls=':');axs[0,j].set_title(label);axs[1,j].plot(tm,q.proxy_dT_C,color='#246581');good=q.in_marginal_training_box;axs[2,j].plot(tm,q.APD_heat_pathway_ms,color='gray',alpha=.4,label='Outside marginal box');axs[2,j].plot(tm,q.APD_heat_pathway_ms.where(good),color='#246581',label='Inside marginal box');axs[2,j].scatter(pd.to_datetime(zz.time_utc),zz.direct_APD_ms,color='#b45c33',s=18,label='Direct 60-beat simulation',zorder=4);axs[2,j].tick_params(axis='x',rotation=30)
axs[0,0].set_ylabel('Temperature (°C)');axs[1,0].set_ylabel('Core offset proxy (°C)');axs[2,0].set_ylabel('Hypothetical APD90 (ms)');axs[0,0].legend(fontsize=8);axs[2,0].legend(fontsize=7.4);fig.suptitle('ERA5 meteorology; zero-pollutant counterfactual (not observed APD)')
for ext in ('pdf','svg','png'):fig.savefig(out/f'fig10_era5_replay.{ext}',dpi=240)
plt.close(fig)
