"""Direct-simulator held-out calibration; not observational patient calibration."""
from pathlib import Path
import sys,os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
root=Path(__file__).resolve().parent;sys.path[:0]=[str(root.parent),str(root.parent/'phase2')]
import numpy as np,pandas as pd
from scipy.stats import truncnorm,kstest
from scipy.special import logsumexp
from sim_runner import nom,run
from run_revision import design,predictors
rng=np.random.default_rng(2026123103)
n=32
T=np.array([-.4,0.,.5,1.,1.5,2.]);R=np.array([.2,.1,.45,.9,1.4,1.8]);K=len(T)
lo=np.log([.25,.5]);hi=np.log([1.8,2.]);sd=np.array([.4,.36])
def prior(n):return truncnorm.rvs(lo/sd,hi/sd,scale=sd,size=(n,2),random_state=rng)
tr=design('train');ok=tr[2];m=predictors()['quadratic_ridge'];m.fit(tr[0][ok],tr[1][ok])
def pred(q,t,r):
    k=len(t);x=np.zeros((len(q)*k,6));x[:,0]=np.repeat(q[:,0],k);x[:,4]=np.tile(t,len(q));x[:,5]=np.log1p(np.tile(r,len(q))*np.exp(np.repeat(q[:,1],k)))
    return np.exp(m.predict(x)).reshape(len(q),k)
def moments(q,t,r):
    mu=pred(q,t,r);h=1e-3
    dt=(pred(q,t+h,r)-pred(q,t-h,r))/(2*h);dr=(pred(q,t,r*np.exp(h))-pred(q,t,r*np.exp(-h)))/(2*h)
    sigma=np.sqrt(15**2+10**2+(.15*dt)**2+(.15*dr)**2)
    return mu,sigma
def ll(y,mu,s):return (-.5*((y-mu)/s)**2-np.log(s)).sum(1)
u=(np.arange(81)+.5)/81;qx=[truncnorm.ppf(u,lo[i]/sd[i],hi[i]/sd[i],scale=sd[i]) for i in range(2)];g=np.array(np.meshgrid(*qx,indexing='ij')).reshape(2,-1).T
truth=prior(n);trueT=np.tile(T,(n,1))+rng.normal(0,.15,(n,K));trueR=np.tile(R,(n,1))*np.exp(rng.normal(0,.15,(n,K)))
x=np.tile(nom,(n*K,1));x[:,0]=np.repeat(np.exp(truth[:,0]),K);x[:,7]=np.repeat(np.exp(truth[:,1]),K);x[:,8]=trueT.ravel();x[:,9]=trueR.ravel();x[:,10]=60000/(60+8.5*x[:,8])
s0=np.load(root.parent/'phase2/state_M_regenerated.npy')
o,st,elapsed=run(x,s0,60,.04,'phase3_sbc_truth');o=o.reshape(n,K,-1)
valid=(o[:,:,12]==0)&(o[:,:,10]==0)&np.isfinite(o[:,:,0])&(o[:,:,0]>0)
y=o[:,:,0]+rng.normal(0,15,(n,K))
raw=[]
for i in range(n):
    for k in range(K):raw.append(dict(rep=i,condition=k,log_sKr=truth[i,0],log_rho=truth[i,1],nominal_T=T[k],nominal_ROS=R[k],actual_T=trueT[i,k],actual_ROS=trueR[i,k],APD90=o[i,k,0],EAD=o[i,k,10],fail=o[i,k,12],observed=y[i,k],valid=valid[i,k]))
pd.DataFrame(raw).to_csv(root/'sbc_direct_truth.csv',index=False)
rows=[]
for i in range(n):
    if not valid[i].all():continue
    imp=prior(4096)
    for method,q in [('importance',imp),('prior_mass_grid',g)]:
        mu,s=moments(q,T,R);lw=ll(y[i],mu,s);w=np.exp(lw-logsumexp(lw))
        for j,p in enumerate(['log_sKr','log_rho']):
            order=np.argsort(q[:,j]);cdf=np.cumsum(w[order]);v=q[order,j];l,h=np.interp([.025,.975],cdf,v)
            rows.append(dict(rep=i,method=method,param=p,true=truth[i,j],postmean=w@q[:,j],lo95=l,hi95=h,covered95=int(l<=truth[i,j]<=h),pit=w[q[:,j]<=truth[i,j]].sum(),ESS=1/(w@w)))
d=pd.DataFrame(rows);d.to_csv(root/'sbc_direct_results.csv',index=False)
summ=[]
for (method,param),zz in d.groupby(['method','param']):
    summ.append(dict(method=method,param=param,n=len(zz),n_total=n,coverage95=zz.covered95.mean(),median_ESS=zz.ESS.median(),rmse=np.sqrt(np.mean((zz.postmean-zz.true)**2)),median_width=(zz.hi95-zz.lo95).median(),pit_KS=kstest(zz.pit,'uniform').statistic,pit_p=kstest(zz.pit,'uniform').pvalue))
pd.DataFrame(summ).to_csv(root/'sbc_direct_summary.csv',index=False)
print('direct valid subjects',valid.all(1).sum(),'of',n,'elapsed',elapsed,flush=True);print(pd.DataFrame(summ),flush=True)

# Cross-family reality: baseline/main-effects from ToR M, joint held out. Use the
# TP model surrogate; arbitrary offset adjusted by using within-cell changes.
tor=pd.read_csv(root.parent/'phase2/tor_matched_cells.csv');tor=tor[(tor.celltype==2)&(tor.beat==60)].set_index('case')
t=np.array([0.,1.,0.,1.]);r=np.array([0.,.15,.035,.185]);obs=tor.loc[['base','heat_plus_ROS','pm10','joint'],'apd90_ms'].to_numpy()
mu=pred(g,t,r);delta=mu-mu[:,0:1];target=obs-obs[0];w=np.exp(-.5*np.sum(((delta[:,1:3]-target[None,1:3])/15)**2,axis=1));w/=w.sum()
nm=delta[:,3];order=np.argsort(nm);ci=np.interp([.025,.975],np.cumsum(w[order]),nm[order]);row=dict(reality='ToR-dynCl M',calibration_heat=target[1],calibration_pollution=target[2],held_joint=target[3],pred_joint_mean=w@nm,pred_joint_lo95=ci[0],pred_joint_hi95=ci[1],error=w@nm-target[3],ESS_grid=1/(w@w))
pd.DataFrame([row]).to_csv(root/'cross_family_inference.csv',index=False);print(row,flush=True)
