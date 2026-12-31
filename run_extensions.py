"""Additional exploratory benchmarks on archival synthetic simulations."""
import sys, json, csv, os
from pathlib import Path
os.environ["OMP_NUM_THREADS"]="1"
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
from threadpoolctl import threadpool_limits
from run_revision import DATA,OUT,ROOT,design,predictors,SEED
sys.path.insert(0,str(ROOT/"original"/"code"))
import forecast,emu

def save(name,rows):
    with (OUT/name).open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)

def features(z, rows, rng, fe):
    idx=z["K"][rows];pid=z["P"][rows]
    a,pm=fe[2].mean(0),fe[3].mean(0)
    base=np.array([forecast.baseline_obs(z,i,rng)[0].mean() for i in range(len(z["th"]))])[pid]
    return np.column_stack([a[idx],pm[idx],a[idx-6],pm[idx-6],a[idx-24],pm[idx-24],base])

def main():
    kinds=("heat_smoke","cold_smog")
    trainx=[];trainy=[];testx=[];testy=[];testpid=[];testday=[]
    regen=[]
    for j,kind in enumerate(kinds):
        train=np.load(DATA/("trainep_"+kind+".npz"))
        rows=np.where((train["K"]//24>=12)&(train["K"]//24<=17))[0]
        rg=np.random.default_rng(4242+j)
        fe=forecast.forecast_env(train,1,10,rg)
        trainx.append(features(train,rows,rg,fe));trainy.append(emu.event(train["out"][rows]).astype(int))
        z=np.load(DATA/("reality_"+kind+".npz"));fc=np.load(DATA/("fc_"+kind+".npz"))
        rg=np.random.default_rng(777+j);forecast.forecast_env(z,0,1,rg);fe=forecast.forecast_env(z,1,10,rg)
        x=features(z,fc["rows"],np.random.default_rng(55+j),fe)
        diff=np.max(np.abs(x[:,:2]-fc["feat"][1]))
        regen.append(float(diff));assert diff<1e-9
        testx.append(x);testy.append(fc["y"]);testpid.append(fc["P"]+1000*j);testday.append(fc["K"]//24)
    X,Y=np.vstack(trainx),np.concatenate(trainy)
    XX,y=np.vstack(testx),np.concatenate(testy);pid,day=np.concatenate(testpid),np.concatenate(testday)
    m=HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=15,l2_regularization=2,random_state=SEED).fit(X,Y)
    p=m.predict_proba(XX)[:,1];prev=y.mean();daily=[]
    for i in np.unique(pid):
        yy=[];pp=[]
        for d in np.unique(day[pid==i]):
            k=(pid==i)&(day==d);yy.append(y[k].max());pp.append(p[k].max())
        if len(set(yy))==2:daily.append(roc_auc_score(yy,pp))
    k=np.argsort(-p,kind="stable")[:int(np.ceil(len(y)*.1))]
    tpr=y[k].sum()/y.sum();fpr=(1-y[k]).sum()/(1-y).sum()
    row=dict(method="gradient_boost_lagged",n=len(y),prevalence=float(prev),roc_auc=roc_auc_score(y,p),
             average_precision=average_precision_score(y,p),ppv_top_10=y[k].mean(),eligible_patients_daily=len(daily),
             daily_macro_auc=float(np.mean(daily)),top10_tpr=tpr,top10_fpr=fpr)
    for a in (.01,.001):
        w=np.where(y==1,a/prev,(1-a)/(1-prev));row[f"ap_at_{a}"]=average_precision_score(y,p,sample_weight=w)
        row[f"ppv_at_{a}"]=a*tpr/(a*tpr+(1-a)*fpr)
    save("gradient_boost_decision.csv",[row])
    np.save(OUT/"gradient_boost_predictions.npy",p)
    # paired counterfactual outcomes; cumulative gain after grouping ties.
    benefits=[]; pred=np.load(DATA/"fc_predictions.npz")
    cf_benefit=[]
    for kind in kinds:
        fc=np.load(DATA/("fc_"+kind+".npz"));cf=np.load(DATA/("cf_"+kind+".npz"))
        assert np.array_equal(np.where(cf["sel"])[0],fc["rows"])
        cf_benefit.append(fc["y"]-emu.event(cf["ros_half"]).astype(int))
    b=np.concatenate(cf_benefit)
    for method,score in [("gradient_boost_lagged",p)]+[(n,np.concatenate([pred[f"{k}|1|{n}"] for k in kinds])) for n in ("pers","pop","nopoll","lr","lr_base")]:
        ix=np.argsort(-score,kind="stable");ss=score[ix]
        ends=np.r_[np.flatnonzero(np.diff(ss)!=0)+1,len(ss)]
        frac=np.r_[0,ends/len(ss)];cum=np.r_[0,np.cumsum(b[ix])[ends-1]]
        advantage=cum-frac*b.sum()
        benefits.append(dict(method=method,total_net_events=int(b.sum()),area_qini_events=float(np.trapezoid(advantage,frac)),gain_at_10pct=float(np.interp(.1,frac,cum))))
        np.savetxt(OUT/("qini_"+method+".csv"),np.column_stack([frac,cum,advantage]),delimiter=",",header="fraction,net_benefit,excess_over_random",comments="")
    save("paired_uplift.csv",benefits)
    # Local sensitivity of APD to log conductance scales, log(s_ox), log(g_R).
    tr=design("train");ok=tr[2];mdl=predictors()["quadratic_ridge"]
    mdl.fit(tr[0][ok],tr[1][ok])
    estimates=[];ess=[]
    for kind in kinds:
        z=np.load(DATA/("reality_"+kind+".npz"));post=np.load(DATA/("post_"+kind+".npz"))
        for i in range(len(z["th"])):
            rows=(z["P"]==i)&(z["K"]//24<8)&(z["out"][:,12]==0)
            dt=z["dT_true"][rows];ros=z["rose"][z["K"][rows]]
            param=np.r_[np.log(z["th"][i]),np.log(z["gR"][i])]
            def f(q):
                x=np.column_stack([np.tile(q[:4],(len(ros),1)),dt,np.log1p(ros*np.exp(q[4]+q[5]))])
                return np.exp(mdl.predict(x))
            h=1e-4;J=np.column_stack([(f(param+q*h)-f(param-q*h))/(2*h) for q in np.eye(6)])
            sv=np.linalg.svd(J/np.sqrt(15**2+10**2),compute_uv=False)
            estimates.append(dict(kind=kind,patient=i,n_obs=len(dt),rank_tol_1e_6=int(np.sum(sv>sv[0]*1e-6)),
                                  largest_singular=sv[0],smallest_singular=sv[-1],max_identical_column_difference=np.max(np.abs(J[:,4]-J[:,5]))))
        ess.append(dict(kind=kind,median_final_ess=float(np.median(post["ess"][:,-1])),min_final_ess=float(np.min(post["ess"][:,-1])),n=len(post["ess"])))
    save("local_identifiability.csv",estimates);save("posterior_ess.csv",ess)
    print("Forecast regeneration max abs differences",regen,"training n",len(Y),flush=True)
    print("Gradient boosting",row,"Qini",benefits,flush=True)

if __name__=="__main__":
    with threadpool_limits(limits=1): main()
