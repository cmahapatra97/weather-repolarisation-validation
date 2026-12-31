# Protocol recorded locally before new simulation outputs: joint draws conditional on the previous model family.
# Not a prospective externally registered protocol.
from sim_runner import root, idx, nom, run
import numpy as np, pandas as pd, json
from scipy.stats import qmc, truncnorm, spearmanr
from pathlib import Path
PAR={'qNa':(1.5,2.5),'qCaL':(1.8,2.6),'qto':(2.,4.),'qKr':(2.,4.),'qKs':(2.,4.),'qg':(1.2,1.6),'qpump':(1.5,3.),'qrel':(1.5,3.),'gNaL0':(.00375,.015),'kNaL':(1.5,6.),'kCaL':(.2,.8),'kleak':(1.,4.),'hr_slope':(5.,12.)}
# Scrambled Sobol draws, independent uniform structural priors, same original truncated virtual-population priors.
pnames=['sKr','sKs','sCaL','sNaL','sox']
sd=np.array([.35,.3,.15,.4,.3]); lo=np.array([.25,.4,.75,.5,.5]);hi=np.array([1.8,1.6,1.35,3.,2.])
def sample(m):
    u=qmc.Sobol(18,scramble=True,seed=76121).random_base2(m)
    bounds=np.array(list(PAR.values()))
    st=qmc.scale(u[:,:13],bounds[:,0],bounds[:,1])
    patients=np.exp(truncnorm.ppf(u[:,13:],np.log(lo)/sd,np.log(hi)/sd,scale=sd))
    return st,patients
def construct(st,pats,conditions):
    n=len(st);x=np.tile(nom,(n*4,1))
    for i,(d,r) in enumerate(conditions):
        z=x[i*n:(i+1)*n]
        for j,k in enumerate(PAR):
            if k!='hr_slope': z[:,idx[k]]=st[:,j]
        for j,k in enumerate(pnames):z[:,idx[k]]=pats[:,j]
        z[:,8]=d;z[:,9]=r;z[:,10]=60000/(60+st[:,-1]*d)
    return x
def summarize(o,tag,st,pats):
    a=o[...,0]; ok=np.all(np.isfinite(a)&(o[...,12]==0)&(o[...,10]==0),axis=0)
    dd=a[2]-a[0]; pp=a[1]-a[0]; ix=a[3]-a[2]-a[1]+a[0]
    dat=pd.DataFrame(st,columns=list(PAR))
    for j,k in enumerate(pnames):dat[k]=pats[:,j]
    dat['clean_APD']=a[0]; dat['poll_APD']=a[1]; dat['heat_APD']=a[2];dat['joint_APD']=a[3];dat['a_ms']=dd;dat['b_ms']=pp;dat['delta_ms']=ix;dat['complete_valid']=ok
    for beta in [.002,.005,.01,.02]:
        r=np.exp(beta*(dd+pp+ix))-np.exp(beta*dd)-np.exp(beta*pp)+1
        dat['reri_'+str(beta)]=r
    events=(a>=500)|(o[...,10]>0)|(o[...,12]>0)
    for j,k in enumerate(['base','poll','heat','joint']):dat[k+'_event']=events[j]
    dat.to_csv(root/(tag+'.csv'),index=False)
    v=dat[ok];q=lambda k: [float(x) for x in np.quantile(v[k],[.025,.5,.975])]
    d={'n_draws':len(dat),'n_complete':int(ok.sum()),'heat_quantiles':q('a_ms'),'poll_quantiles':q('b_ms'),'interaction_quantiles':q('delta_ms'),'fraction_heat_positive':float((v.a_ms>0).mean()),'fraction_poll_positive':float((v.b_ms>0).mean()),
       'event_risk':events.mean(axis=1).tolist(),'additive_event_difference':float(events[3].mean()-events[2].mean()-events[1].mean()+events[0].mean())}
    for beta in [.002,.005,.01,.02]:
        k='reri_'+str(beta);d[k]={'quantiles':q(k),'fraction_positive':float((v[k]>0).mean())}
    (root/(tag+'.json')).write_text(json.dumps(d,indent=2))
    print(tag,json.dumps(d,indent=2),flush=True)
    corr=[]
    for k in PAR:
        for target in ['a_ms','b_ms','delta_ms','reri_0.01']:
            a,b=spearmanr(v[k],v[target]);corr.append((k,target,a,b))
    pd.DataFrame(corr,columns=['assumption','endpoint','spearman_r','p_unadjusted']).to_csv(root/(tag+'_rank.csv'),index=False)
if __name__=='__main__':
    state=np.load(root/'state_M_regenerated.npy')
    st,pats=sample(7);cond=[(0.,0.),(0.,.035),(1.,.15),(1.,.185)]
    o,s,t=run(construct(st,pats,cond),state,20,.04,'uq_joint_small20');o=o.reshape(4,len(st),24)
    np.savez(root/'uq_joint_small20.npz',out=o,structural=st,patients=pats,conditions=cond,elapsed=t)
    summarize(o,'uq_joint_small20',st,pats)
    # Nested first 16 Sobol draws, independent 60-beat re-evaluation to quantify drift.
    st,pats=st[:16],pats[:16];oo,ss,t=run(construct(st,pats,cond),state,60,.04,'uq_joint_small60_check');oo=oo.reshape(4,len(st),24)
    np.savez(root/'uq_joint_small60_check.npz',out=oo,structural=st,patients=pats,conditions=cond,elapsed=t)
    summarize(oo,'uq_joint_small60_check',st,pats)
    print('drift median/max abs',np.median(abs(o[:,:16,0]-oo[:,:,0])),np.max(abs(o[:,:16,0]-oo[:,:,0])),flush=True)
