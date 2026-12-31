
import numpy as np
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.preprocessing import StandardScaler
from scipy.stats import norm
APD, EAD, FAIL = 0, 10, 12
BOX_LO = np.array([0.2, 0.3, 0.7, 0.4, 0.4]); BOX_HI = np.array([2.0, 2.0, 1.4, 3.5, 2.5])   # sKr,sKs,sCaL,sNaL,sox
DT_BOX = (-1.0, 3.5); ROS_BOX = (0.0, 2.2)
POP_SD = np.array([0.40, 0.30, 0.15, 0.40, 0.30])       # log-scale SD of the virtual-patient population
def feats(th, dT, ros):
    th = np.atleast_2d(th); return np.column_stack([np.log(th), np.broadcast_to(dT, len(th)), np.broadcast_to(ros, len(th))])
def load(name):
    z = np.load(f'{name}.npz'); return z['th'], z['dT'], z['ros'], z['out']
def other_event(out): return (out[:, EAD] > 0) | (out[:, FAIL] > 0)           # early afterdepolarisation or failure to fire/repolarise
def event(out, thr=500.0): return (out[:, APD] >= thr) | other_event(out)

class Emu:
    """Digital-twin emulator. (i) Ensemble of K tanh MLPs for ln APD90, member k trained on 4 of 5 folds so that the
    left-out fold gives honest out-of-fold residuals; (ii) ensemble of MLP classifiers for the non-APD events (EAD or failure)."""
    def __init__(self, K=5, hidden=(96, 96, 96), seed=0, chidden=(64, 64)):
        self.K, self.hidden, self.seed, self.chidden = K, hidden, seed, chidden
    def fit(self, th, dT, ros, out):
        X = feats(th, dT, ros); self.sx = StandardScaler().fit(X); Xs = self.sx.transform(X)
        ok = out[:, FAIL] == 0                                                    # regression only where a normal AP exists
        y = np.log(out[:, APD]); self.m, self.s = y[ok].mean(), y[ok].std(); ys = (y - self.m) / self.s
        rng = np.random.default_rng(self.seed); folds = rng.permutation(len(X)) % self.K
        self.members, self.cmembers = [], []; oof = np.full(len(X), np.nan); coof = np.zeros(len(X)); lab = other_event(out).astype(int)
        for k in range(self.K):
            tr = (folds != k) & ok
            net = MLPRegressor(hidden_layer_sizes=self.hidden, activation='tanh', solver='adam', learning_rate_init=3e-3, batch_size=128,
                               max_iter=1500, tol=1e-8, n_iter_no_change=60, early_stopping=True, validation_fraction=0.1, alpha=1e-6, random_state=self.seed + k)
            net.fit(Xs[tr], ys[tr]); self.members.append(net)
            te = (folds == k) & ok; oof[te] = net.predict(Xs[te]) * self.s + self.m
            clf = MLPClassifier(hidden_layer_sizes=self.chidden, activation='tanh', solver='adam', learning_rate_init=3e-3, batch_size=128,
                                max_iter=800, tol=1e-7, n_iter_no_change=40, early_stopping=True, validation_fraction=0.1, alpha=1e-5, random_state=self.seed + 50 + k)
            clf.fit(Xs[folds != k], lab[folds != k]); self.cmembers.append(clf); coof[folds == k] = clf.predict_proba(Xs[folds == k])[:, 1]
        self.sig_oof = float(np.std(y[ok] - oof[ok])); self.oof = oof; self.coof = coof
        return self
    def members_pred(self, th, dT, ros):
        Xs = self.sx.transform(feats(th, dT, ros)); return np.stack([m.predict(Xs) * self.s + self.m for m in self.members])
    def predict(self, th, dT, ros):
        P = self.members_pred(th, dT, ros); return P.mean(0), P.std(0)
    def fit_sigma(self, nb=10):
        """Residual SD of ln APD90 as a function of the predicted ln APD90, from the out-of-fold residuals (decile bins, linear interpolation)."""
        ok = np.isfinite(self.oof); m = self.oof[ok]; r = self.res_oof[ok]; q = np.quantile(m, np.linspace(0, 1, nb + 1)); c, s = [], []
        for k in range(nb):
            sel = (m >= q[k]) & ((m <= q[k + 1]) if k == nb - 1 else (m < q[k + 1])); c.append(m[sel].mean()); s.append(np.sqrt(np.mean(r[sel]**2)))
        self.sig_c, self.sig_v = np.array(c), np.array(s); return self
    def sig_at(self, mu):
        return np.interp(mu, self.sig_c, self.sig_v) if hasattr(self, 'sig_c') else np.full(np.shape(mu), self.sig_oof)
    def p_other(self, th, dT, ros):
        Xs = self.sx.transform(feats(th, dT, ros)); return np.mean([c.predict_proba(Xs)[:, 1] for c in self.cmembers], 0)
    def p_event(self, th, dT, ros, thr=500.0, extra_sd=0.0):
        mu, sd = self.predict(th, dT, ros); tot = np.sqrt(sd**2 + self.sig_at(mu)**2 + extra_sd**2)
        pa = norm.sf((np.log(thr) - mu) / tot); po = self.p_other(th, dT, ros)
        return 1 - (1 - pa) * (1 - po)
