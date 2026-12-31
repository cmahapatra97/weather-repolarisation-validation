# Direct-simulation check of the heat-pollution interaction (Methods, "Direct-simulation check").
# Reads factorial.npz (400 patients x 4 conditions, from factorial_job.py) and emu_model.pkl; writes factorial_check.json.
import os, sys, pickle, json
os.environ['OMP_NUM_THREADS'] = '2'
import numpy as np
sys.path.insert(0, os.getcwd())
import emu
from sklearn.metrics import roc_auc_score
F = np.load('factorial.npz'); th, conds, out = F['th'], F['conds'], F['out']
E = pickle.load(open('emu_model.pkl', 'rb'))
Y = np.array([emu.event(out[k]) for k in range(4)], float)
P = np.array([E.p_event(th, np.full(400, d), np.full(400, r)) for d, r in conds])
def S_of(R): m = R.mean(1); return m[3] - (m[1] + m[2] - m[0])
rng = np.random.default_rng(2026); B = 10000
idx = rng.integers(0, 400, (B, 400))
sd_ = np.array([S_of(Y[:, i]) for i in idx]); se_ = np.array([S_of(P[:, i]) for i in idx]); df_ = sd_ - se_
ci = lambda x: np.percentile(x, [2.5, 97.5]).round(4).tolist()
res = dict(S_dir=S_of(Y), S_dir_ci=ci(sd_), S_emu=S_of(P), S_emu_ci=ci(se_), diff_dir_minus_emu=S_of(Y) - S_of(P), diff_ci=ci(df_),
           brier=float(np.mean((P - Y) ** 2)), brier_clim=float(np.mean((Y.mean() - Y) ** 2)), auc=float(roc_auc_score(Y.ravel(), P.ravel())), n=int(Y.size), events=int(Y.sum()))
json.dump(res, open('factorial_check.json', 'w'), indent=1)
