from pathlib import Path
import numpy as np,pandas as pd,json,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent; f=root/'figures';f.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
def save(fig,name):
    fig.savefig(f/(name+'.pdf'),bbox_inches='tight');fig.savefig(f/(name+'.svg'),bbox_inches='tight');fig.savefig(f/(name+'.png'),dpi=160,bbox_inches='tight');plt.close(fig)
tp=pd.read_csv(root/'tp06_matched_cells.csv')
tor=pd.read_csv(root/'tor_matched_cells.csv');tor=tor[tor.beat==60]
data=[]
for label,d,ctype in [('TP06 M (full)',tp[(tp.celltype==1)&(tp.design=='full')],1),('TP06 M (partial)',tp[(tp.celltype==1)&(tp.design=='partial_matched')],1),('ToR-dynCl M',tor[tor.celltype==2],2),('TP06 endo (partial)',tp[(tp.celltype==2)&(tp.design=='partial_matched')],2),('ToR-dynCl endo',tor[tor.celltype==0],0)]:
    v=d.set_index('case').apd90_ms;b=v['base'];a=v.heat_plus_ROS-b;p=v.pm10-b;delta=v.joint-v.heat_plus_ROS-v.pm10+b
    beta=np.log(1.02)/p
    data.append(dict(model=label,baseline=b,direct_heat=v.heat_only_ported-b,heat=a,pm=p,joint=v.joint-b,delta=delta,beta_PMmatch=beta,RR_heat=np.exp(beta*a),RERI_PMmatch=np.exp(beta*(a+p+delta))-np.exp(beta*a)-1.02+1))
d=pd.DataFrame(data);d.to_csv(root/'cross_model_effects.csv',index=False)
fig,ax=plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
pos=np.arange(len(d));ax[0].barh(pos-.17,d.direct_heat,height=.33,label='Heat only',color='#537b9b');ax[0].barh(pos+.17,d.heat,height=.33,label='Heat + oxidative coupling',color='#b36e42')
ax[0].set_yticks(pos,d.model);ax[0].invert_yaxis();ax[0].axvline(0,color='black',lw=.8);ax[0].set(xlabel='APD90 change (ms)',title='A  Dependence on model and coupling');ax[0].legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.13),ncol=2,fontsize=8)
ax[1].scatter(d.pm,pos-.13,label='PM2.5 +10 µg/m³',color='#437448');ax[1].scatter(d.delta,pos+.13,label='APD interaction',color='#8b517b',marker='s');ax[1].set_yticks(pos,d.model);ax[1].invert_yaxis();ax[1].axvline(0,color='black',lw=.8);ax[1].set(xlabel='APD90 contrast (ms)',title='B  Pollution and interaction');ax[1].legend(frameon=False)
save(fig,'fig6_cross_model')
d=pd.read_csv(root/'uq_primary60.csv');u=json.loads((root/'uq_primary60.json').read_text())
fig,ax=plt.subplots(1,3,figsize=(10.8,3.8),layout='constrained')
ax[0].hist(d.a_ms,bins=14,color='#537b9b',edgecolor='white');ax[0].axvline(0,color='black',ls='--');ax[0].set(xlabel='Heat effect (ms)',ylabel='Joint draws',title='A  Heat')
ax[1].hist(d.b_ms,bins=14,color='#437448',edgecolor='white');ax[1].set(xlabel='PM2.5 effect (ms)',title='B  PM2.5 +10 µg/m³')
bs=[.002,.005,.01,.02];y=[100*u['reri_'+str(b)]['fraction_positive'] for b in bs];ax[2].plot(bs,y,'o-',color='#8b517b');ax[2].set(xlabel='Illustrative slope β (ms⁻¹)',ylabel='RERI > 0 (% draws)',ylim=(0,10),xlim=(0,.022),title='C  Interaction sign')
for b,v in zip(bs,y):ax[2].annotate(f'{v:.1f}%',(b,v),xytext=(0,7),textcoords='offset points',ha='center',fontsize=9)
save(fig,'fig7_global_uncertainty')
a=pd.read_csv(root/'adaptive_verification.csv');s=pd.read_csv(root/'adaptive_selected.csv')
fig,ax=plt.subplots(1,2,figsize=(10.8,4.0),layout='constrained')
for name,g in a.groupby('case'):
    b=g[(g.method=='BDF')&(g.rtol==1e-8)].iloc[0];q=g[g.method=='fixed_RL_Euler'].sort_values('sample_dt_ms');ax[0].plot(q.sample_dt_ms,abs(q.dVdt-b.dVdt),'-o',label=name.replace('_',' '))
ax[0].set(xlabel='Fixed step (ms)',ylabel='|Upstroke error vs BDF| (mV/ms)',title='A  Numerical convergence');ax[0].legend(frameon=False,fontsize=8)
s=s[s.archive_index.isin([2573,3495,2827])];names=['0.04 ms','0.02 ms','0.01 ms','0.005 ms','BDF','Radau']
for nam,g in s.groupby('archive_index'):
    q=g[g.method=='fixed_RL_Euler'].sort_values('sample_dt_ms',ascending=False);y=np.r_[q.APD90,g[g.method=='BDF'].APD90,g[g.method=='Radau'].APD90];ax[1].plot(names,y,'o-',label=f'Case {nam}')
ax[1].axhline(500,color='black',ls='--',lw=.9);ax[1].set(ylabel='APD90 (ms)',title='B  Threshold classification');ax[1].tick_params(axis='x',rotation=20);ax[1].legend(frameon=False,fontsize=8)
save(fig,'fig8_numerical_verification')
print('cross-model effects',pd.read_csv(root/'cross_model_effects.csv').to_string(index=False))
