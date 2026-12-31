"""Synthetic decision stress tests: held-out high-joint exposure and prevalence-weighted net benefit.
No real event outcomes, no clinical utility claim.
"""
import sys,os
from pathlib import Path
root=Path(__file__).resolve().parent;sys.path.insert(0,str(root.parent))
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from run_extensions import *
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import pandas as pd
kinds=['heat_smoke','cold_smog'];trainx=[];trainy=[];testx=[];testy=[]
for j,kind in enumerate(kinds):
    train=np.load(DATA/('trainep_'+kind+'.npz'));rows=np.where((train['K']//24>=12)&(train['K']//24<=17))[0]
    rg=np.random.default_rng(4242+j); fe=forecast.forecast_env(train,1,10,rg)
    trainx.append(features(train,rows,rg,fe));trainy.append(emu.event(train['out'][rows]).astype(int))
    z=np.load(DATA/('reality_'+kind+'.npz'));fc=np.load(DATA/('fc_'+kind+'.npz'));rg=np.random.default_rng(777+j);forecast.forecast_env(z,0,1,rg);fe=forecast.forecast_env(z,1,10,rg)
    testx.append(features(z,fc['rows'],np.random.default_rng(55+j),fe));testy.append(fc['y'])
X,Y=np.vstack(trainx),np.concatenate(trainy);XX,y=np.vstack(testx),np.concatenate(testy)
# Predefined upper-quartile exposure threshold per dimension using training inputs only.
cut=np.quantile(X[:,:2],.75,axis=0);trainmask=~((X[:,0]>cut[0])&(X[:,1]>cut[1]));testmask=(XX[:,0]>cut[0])&(XX[:,1]>cut[1])
rows=[]
for name,m in [('logistic_lags',make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000))),('gradient_boost_lags',HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=15,l2_regularization=2,random_state=SEED))]:
    m.fit(X[trainmask],Y[trainmask]);yy=y[testmask];p=m.predict_proba(XX[testmask])[:,1] if testmask.any() else np.array([])
    rows.append(dict(method=name,ntrain=int(trainmask.sum()),n_test=int(testmask.sum()),events=int(yy.sum()),temperature_cut=cut[0],pm_cut=cut[1],AP=average_precision_score(yy,p) if yy.sum() else np.nan,AUC=roc_auc_score(yy,p) if len(np.unique(yy))==2 else np.nan))
pd.DataFrame(rows).to_csv(root/'decision_held_joint.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False),flush=True)
# Standard decision curve under illustrative prior-probability shift: adjust score odds by class prior and weight outcomes.
z=np.load(DATA/'fc_predictions.npz')
scores={k:np.concatenate([z[f'{kind}|1|{k}'] for kind in kinds]) for k in ['pers','lr_base']}
scores['gradient_boost_lagged']=np.load(OUT/'gradient_boost_predictions.npy')
rows=[];prev=y.mean()
for tar in [.01,.001]:
    w=np.where(y==1,tar/prev,(1-tar)/(1-prev))
    for pt in [.001,.005,.01,.02,.05]:
        for name,s in scores.items():
            s=np.clip(s,1e-9,1-1e-9);od=s/(1-s)*((tar/(1-tar))/(prev/(1-prev)));p=od/(1+od);a=p>=pt
            nb=((w*y*a).sum()-(w*(1-y)*a).sum()*pt/(1-pt))/w.sum()
            rows.append(dict(target_prevalence=tar,threshold=pt,method=name,net_benefit=nb,flag_fraction=(w*a).sum()/w.sum()))
        rows.extend([dict(target_prevalence=tar,threshold=pt,method='alert_all',net_benefit=tar-(1-tar)*pt/(1-pt),flag_fraction=1),dict(target_prevalence=tar,threshold=pt,method='alert_none',net_benefit=0,flag_fraction=0)])
pd.DataFrame(rows).to_csv(root/'decision_curve_illustrative.csv',index=False)
