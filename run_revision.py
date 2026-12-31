"""Reanalysis of archived simulations. No new patients or empirical data."""
from pathlib import Path
import csv, json, time, os
os.environ["OMP_NUM_THREADS"]="1"
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from sklearn.metrics import roc_auc_score, average_precision_score
from threadpoolctl import threadpool_limits
from math import ceil
ROOT=Path(__file__).resolve().parent
DATA=ROOT/"original"/"results"
OUT=ROOT/"new_results"
OUT.mkdir(exist_ok=True)
SEED=20261231

def design(name):
    z=np.load(DATA/(name+".npz"))
    out=z["out"]; th=z["th"]
    X=np.column_stack([np.log(th[:,:4]),z["dT"],np.log1p(z["ros"]*th[:,4])])
    apd=out[:,0]
    ok=(out[:,12]==0)&np.isfinite(apd)&(apd>0)
    return X,np.log(np.maximum(apd,1e-9)),ok,z["dT"],z["ros"]

def predictors():
    return {
      "quadratic_ridge":make_pipeline(StandardScaler(),PolynomialFeatures(2,include_bias=False),Ridge(alpha=1.0)),
      "gradient_boosting":HistGradientBoostingRegressor(max_iter=200,max_leaf_nodes=31,l2_regularization=.5,random_state=SEED),
      "gaussian_process":make_pipeline(StandardScaler(),GaussianProcessRegressor(kernel=Matern(length_scale=2.0,nu=2.5),alpha=0.001,optimizer=None,normalize_y=True)),
      "tanh_MLP":make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(96,96),activation="tanh",max_iter=800,early_stopping=True,validation_fraction=.12,n_iter_no_change=25,learning_rate_init=.003,random_state=SEED))}

def metrics(y,p,q):
    YY,PP=np.exp(y),np.exp(p)
    near=np.abs(YY-500)<=50
    return dict(n=len(y),rmse_ms=float(np.sqrt(np.mean((YY-PP)**2))),mae_ms=float(np.abs(YY-PP).mean()),
      near_n=int(near.sum()),near_mae_ms=float(np.abs(YY[near]-PP[near]).mean()) if near.any() else None,
      coverage=float(np.mean(np.abs(y-p)<=q)),median_width_ms=float(np.median(np.exp(p+q)-np.exp(p-q))))

def conf_q(abs_res,level=.9):
    rank=min(len(abs_res),ceil((len(abs_res)+1)*level))
    return np.sort(abs_res)[rank-1]

def benchmark():
    rng=np.random.default_rng(SEED)
    tr,box,pop=(design(s) for s in ("train","test","poptest"))
    valid=np.where(tr[2])[0]; order=rng.permutation(valid); nc=min(512,len(valid)//5)
    cal,fit=order[:nc],order[nc:]
    rows=[]
    def run(fit,cal,targets,label,n):
      for name,model in predictors().items():
        t=time.perf_counter()
        # standardize target per fit to prevent MLP optimization dominated by intercept
        mu,sd=tr[1][fit].mean(),tr[1][fit].std()
        model.fit(tr[0][fit],(tr[1][fit]-mu)/sd)
        elapsed=time.perf_counter()-t
        predict=lambda X:model.predict(X)*sd+mu
        q=conf_q(np.abs(tr[1][cal]-predict(tr[0][cal])))
        for split,X,y in targets:
          t=time.perf_counter(); p=predict(X); pt=time.perf_counter()-t
          row=dict(design=label,model=name,train_n=len(fit),cal_n=len(cal),test=split,
                   training_s=elapsed,prediction_s=pt,log_interval_radius=float(q),**metrics(y,p,q))
          rows.append(row)
        print(label,n,name,flush=True)
    targets=[(s,d[0][d[2]],d[1][d[2]]) for s,d in [("box",box),("population",pop)]]
    for n in (256,512,1024,2048):
      if len(fit)>=n: run(fit[:n],cal,targets,"nested",n)
    # Deliberately hold combined high exposure out of both fit and calibration.
    moderate=(tr[3]<=2)&(tr[4]<=1.2)
    high=(box[3]>2)&(box[4]>1.2)&box[2]
    mf,mc=fit[moderate[fit]],cal[moderate[cal]]
    print("held combination",len(mf),len(mc),high.sum(),flush=True)
    run(mf,mc,[("high_joint",box[0][high],box[1][high])],"held_joint",len(mf))
    with (OUT/"emulator_benchmark.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)
    return rows

def decisions():
    results=[]
    all_y=[];all_p={}; all_pid=[];all_day=[]
    methods=["pers","pop","nopoll","lr","lr_base"]
    z=np.load(DATA/"fc_predictions.npz")
    for j,kind in enumerate(("heat_smoke","cold_smog")):
      fc=np.load(DATA/("fc_"+kind+".npz"));y=fc["y"];pid=fc["P"]+1000*j;day=fc["K"]//24
      assert np.array_equal(y,z[kind+"|y"])
      assert np.array_equal(fc["P"],z[kind+"|pid"])
      all_y.append(y);all_pid.append(pid);all_day.append(day)
      for m in methods: all_p.setdefault(m,[]).append(z[f"{kind}|1|{m}"])
    y=np.concatenate(all_y);pid=np.concatenate(all_pid);day=np.concatenate(all_day)
    for m,pp in all_p.items():
      p=np.concatenate(pp);prev=y.mean()
      sel=np.argsort(-p,kind="stable")[:ceil(len(y)*.1)]
      tpr=y[sel].sum()/y.sum();fpr=(1-y[sel]).sum()/(1-y).sum()
      daily=[]
      for i in np.unique(pid):
        yy=[];pr=[]
        for d in np.unique(day[pid==i]):
          k=(pid==i)&(day==d);yy.append(y[k].max());pr.append(p[k].max())
        if len(set(yy))==2: daily.append(roc_auc_score(yy,pr))
      row=dict(method=m,n=len(y),prevalence=float(prev),roc_auc=roc_auc_score(y,p),average_precision=average_precision_score(y,p),
               ppv_top_10=float(y[sel].mean()),eligible_patients_daily=len(daily),daily_macro_auc=float(np.mean(daily)),
               top10_tpr=float(tpr),top10_fpr=float(fpr))
      for target in (.01,.001):
        wt=np.where(y==1,target/prev,(1-target)/(1-prev))
        row[f"ap_at_{target}"]=average_precision_score(y,p,sample_weight=wt)
        row[f"ppv_at_{target}"]=float(target*tpr/(target*tpr+(1-target)*fpr))
      results.append(row)
    with (OUT/"decision_reanalysis.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
    return results

if __name__=="__main__":
    with threadpool_limits(limits=1):
        rs=benchmark()
        ds=decisions()
    print("Completed:",len(rs),len(ds),flush=True)
