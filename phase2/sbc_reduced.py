"""Two-parameter surrogate-level simulation-based calibration demonstration.
Only log(sKr) and log(rho=sox*gR) unknown; other multipliers fixed at one.
Not a full patient calibration, and not independent simulator reality.
"""
import sys,os
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
root=Path(__file__).resolve().parent;sys.path.insert(0,str(root.parent))
from run_revision import design,predictors
import numpy as np,pandas as pd,json
from scipy.stats import truncnorm,kstest
from scipy.special import logsumexp
rng=np.random.default_rng(56129)
tr=design('train');ok=tr[2];m=predictors()['quadratic_ridge'];m.fit(tr[0][ok],tr[1][ok])
T=np.array([-.4,0.,.5,1.,1.5,2.]);R=np.array([.2,.1,.45,.9,1.4,1.8])
lo=np.log([.25,.5]);hi=np.log([1.8,2.]);sd=np.array([.4,.36])
def prior(n):
    return truncnorm.rvs(lo/sd,hi/sd,scale=sd,size=(n,2),random_state=rng)
def predict(q,t,r):
    n=len(q);K=len(t);x=np.zeros((n*K,6)); x[:,0]=np.repeat(q[:,0],K);x[:,4]=np.tile(t,n);x[:,5]=np.log1p(np.tile(r,n)*np.exp(np.repeat(q[:,1],K)))
    return np.exp(m.predict(x)).reshape(n,K)
def moments(q):
    mu=predict(q,T,R);h=1e-3
    dT=(predict(q,T+h,R)-predict(q,T-h,R))/(2*h);dR=(predict(q,T,R*np.exp(h))-predict(q,T,R*np.exp(-h)))/(2*h)
    sigma=np.sqrt(15**2+10**2+(.15*dT)**2+(.15*dR)**2)
    return mu,sigma
def loglik(y,mu,sigma):
    return (-.5*((y-mu)/sigma)**2-np.log(sigma)).sum(1)
# midpoint equal-prior-mass grid approximates prior integral, so uniform weights.
u=(np.arange(81)+.5)/81
qx=[truncnorm.ppf(u,lo[i]/sd[i],hi[i]/sd[i],scale=sd[i]) for i in range(2)]
g=np.array(np.meshgrid(*qx,indexing='ij')).reshape(2,-1).T
muG,sG=moments(g); rows=[]
for rep in range(64):
    truth=prior(1);mu,s=moments(truth);y=rng.normal(mu[0],s[0])
    imp=prior(4096);muI,sI=moments(imp)
    for name,Q,M,S in [('prior_importance',imp,muI,sI),('prior_mass_grid',g,muG,sG)]:
        lw=loglik(y,M,S); w=np.exp(lw-logsumexp(lw));ess=1/(w@w)
        for j,k in enumerate(['log_sKr','log_rho']):
            order=np.argsort(Q[:,j]);cdf=np.cumsum(w[order]);v=Q[order,j]
            lo95,hi95=np.interp([.025,.975],cdf,v);pit=w[Q[:,j]<=truth[0,j]].sum()
            rows.append(dict(rep=rep,method=name,param=k,truth=truth[0,j],posterior_mean=w@Q[:,j],pit=pit,covered95=int(lo95<=truth[0,j]<=hi95),width95=hi95-lo95,ESS=ess))
d=pd.DataFrame(rows);d.to_csv(root/'sbc_reduced.csv',index=False)
res=[]
for (m,k),z in d.groupby(['method','param']):
    res.append(dict(method=m,param=k,n=len(z),coverage95=z.covered95.mean(),median_ess=z.ESS.median(),rmse=np.sqrt(np.mean((z.posterior_mean-z.truth)**2)),median_width=z.width95.median(),pit_ks_stat=kstest(z.pit,'uniform').statistic,pit_p=kstest(z.pit,'uniform').pvalue))
pd.DataFrame(res).to_csv(root/'sbc_reduced_summary.csv',index=False);print(pd.DataFrame(res).to_string(index=False))
