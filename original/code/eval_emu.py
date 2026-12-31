
import os, sys, pickle, json
os.environ['OMP_NUM_THREADS'] = '1'
sys.path.insert(0, os.getcwd())
import numpy as np, emu
from threadpoolctl import threadpool_limits
from sklearn.metrics import roc_auc_score, brier_score_loss
E = pickle.load(open('emu_model.pkl', 'rb'))
def ece(y, p, nb=10):
    q = np.quantile(p, np.linspace(0, 1, nb + 1)); b = np.clip(np.searchsorted(q, p, side='right') - 1, 0, nb - 1)
    return float(sum(abs(y[b == i].mean() - p[b == i].mean()) * np.mean(b == i) for i in range(nb) if np.any(b == i)))
EDGES = [0, .02, .05, .1, .2, .35, .5, .65, .8, .9, .98, 1.0]
def reliab(y, p, minn=8):
    e = np.array(EDGES); b = np.clip(np.searchsorted(e, p, side='right') - 1, 0, len(e) - 2); r = []
    for k in range(len(e) - 1):
        m = b == k
        if m.sum() >= minn: r.append([float(p[m].mean()), float(y[m].mean()), int(m.sum())])
    return r
R = {}
for name in ('test', 'poptest'):
    th, dT, ros, out = emu.load(name); ok = out[:, 12] == 0
    with threadpool_limits(limits=1): mu, sd = E.predict(th, dT, ros)
    a = out[ok, 0]; pr = np.exp(mu[ok]); res = np.log(out[ok, 0]) - mu[ok]; tot = np.sqrt(sd[ok]**2 + E.sig_at(mu[ok])**2)
    d = dict(n=int(len(out)), n_valid=int(ok.sum()), rmse_ms=float(np.sqrt(np.mean((a - pr)**2))), mae_ms=float(np.mean(np.abs(a - pr))),
             r2_ln=float(1 - np.sum(res**2) / np.sum((np.log(a) - np.log(a).mean())**2)), cover90=float(np.mean(np.abs(res) <= 1.645 * tot)), cover95=float(np.mean(np.abs(res) <= 1.96 * tot)),
             frac_fail=float(np.mean(out[:, 12] > 0)), frac_ead=float(np.mean(out[:, 10] > 0)))
    for thr in (450., 500., 600.):
        y = emu.event(out, thr).astype(float)
        with threadpool_limits(limits=1): p = E.p_event(th, dT, ros, thr=thr)
        d[str(int(thr))] = dict(prev=float(y.mean()), n_event=int(y.sum()), auc=float(roc_auc_score(y, p)) if 0 < y.mean() < 1 else None, brier=float(brier_score_loss(y, p)), brier_clim=float(y.mean() * (1 - y.mean())), ece=ece(y, p), reliab=reliab(y, p))
    R[name] = d
    print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items() if not isinstance(v, dict)})
    for thr in ('450', '500', '600'):
        x = d[thr]; print('  thr', thr, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in x.items() if k != 'reliab'}); 
    print('  reliability @500:', [[round(u, 3), round(v, 3), n] for u, v, n in d['500']['reliab']])
json.dump(R, open('emu_eval_v3.json', 'w'), indent=1)
