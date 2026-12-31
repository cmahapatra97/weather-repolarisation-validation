
import numpy as np, sys, os
sys.path.insert(0, os.getcwd())
import emu, cohort
from scipy.stats import norm
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

MEAS_SD_MS = 15.0      # wearable-like APD90 proxy, additive noise (assumed)
DT_SD = 0.15           # core-temperature proxy noise (degC, assumed)
ROS_LOGSD = 0.15       # relative error of the pollution nowcast (assumed)
DISC_SD_MS = 10.0      # model-discrepancy allowance in the likelihood (documented choice)
PSD = np.array([cohort.SD[k][0] for k in ('sKr','sKs','sCaL','sNaL','sox')])
PLO = np.log(np.array([cohort.SD[k][1] for k in ('sKr','sKs','sCaL','sNaL','sox')])); PHI = np.log(np.array([cohort.SD[k][2] for k in ('sKr','sKs','sCaL','sNaL','sox')]))

class Surrogate:
    """Single small MLP for ln APD90, used only inside the inference loop."""
    def __init__(self, hidden=(64, 64), seed=7): self.h, self.seed = hidden, seed
    def fit(self, E, th, dT, ros, out):
        ok = out[:, 12] == 0; X = emu.feats(th, dT, ros)[ok]; y = np.log(out[ok, 0])
        self.sx = StandardScaler().fit(X); self.m, self.s = y.mean(), y.std()
        self.net = MLPRegressor(hidden_layer_sizes=self.h, activation='tanh', solver='adam', learning_rate_init=3e-3, batch_size=128, max_iter=1500, tol=1e-8,
                                n_iter_no_change=60, early_stopping=True, validation_fraction=0.1, alpha=1e-6, random_state=self.seed).fit(self.sx.transform(X), (y - self.m)/self.s)
        # residual SD from the held-out part of the full ensemble's out-of-fold residuals is not available here: estimate from a fresh split
        return self
    def ln_apd(self, lth, dT, ros):
        X = np.column_stack([lth, np.broadcast_to(dT, len(lth)), np.broadcast_to(ros, len(lth))])
        return self.net.predict(self.sx.transform(X)) * self.s + self.m

def log_prior(lth):                    # truncated normal on ln(theta); constant inside the clip box
    inside = ((lth >= PLO) & (lth <= PHI)).all(1)
    return np.where(inside, norm.logpdf(lth, 0, PSD).sum(1), -np.inf)

def draw_prior(n, rng):
    out = []; need = n
    while need > 0:
        x = rng.normal(0, PSD, (2*need, 5)); x = x[((x >= PLO) & (x <= PHI)).all(1)]; out.append(x[:need]); need -= len(out[-1])
    return np.concatenate(out)

def loglik(S, lth, dT_obs, ros_obs, y_obs, sig_emu):
    """Sum over the N observations of Gaussian log-likelihood in ms, for every row of lth."""
    n, K = len(lth), len(y_obs); ll = np.zeros(n)
    # evaluate in chunks over samples
    for a in range(0, n, 4000):
        b = min(n, a+4000); L = lth[a:b]; r = np.repeat(L, K, axis=0)
        mu = np.exp(S.ln_apd(r, np.tile(dT_obs, b-a), np.tile(ros_obs, b-a))).reshape(b-a, K)
        sd = np.sqrt(MEAS_SD_MS**2 + DISC_SD_MS**2 + (sig_emu*mu)**2)
        ll[a:b] = (-0.5*((y_obs[None, :] - mu)/sd)**2 - np.log(sd)).sum(1)
    return ll

def personalise(S, dT_obs, ros_obs, y_obs, sig_emu, rng, n_iter=5, n=15000, ndraw=300, infl=1.6, df=5):
    """Adaptive importance sampling with a Student-t proposal; returns equally weighted posterior draws of ln(theta) and diagnostics."""
    lth = draw_prior(n, rng); lw = loglik(S, lth, dT_obs, ros_obs, y_obs, sig_emu); lq = log_prior(lth)   # first round: proposal = prior, w = L
    hist = []
    for it in range(n_iter):
        w = np.exp(lw - lw.max()); w /= w.sum(); ess = 1.0/np.sum(w**2); hist.append(float(ess))
        mu = (w[:, None]*lth).sum(0); C = np.cov(lth.T, aweights=w) * infl + 1e-6*np.eye(5)
        from scipy.stats import multivariate_t
        prop = multivariate_t(loc=mu, shape=C, df=df, seed=int(rng.integers(1<<31)))
        lth = prop.rvs(n); lpr = log_prior(lth); good = np.isfinite(lpr)
        lw = np.full(n, -np.inf)
        if good.any(): lw[good] = lpr[good] + loglik(S, lth[good], dT_obs, ros_obs, y_obs, sig_emu) - prop.logpdf(lth[good])
    w = np.exp(lw - lw.max()); w /= w.sum(); ess = 1.0/np.sum(w**2); hist.append(float(ess))
    idx = rng.choice(n, size=ndraw, replace=True, p=w)
    return lth[idx], hist, (w[:, None]*lth).sum(0), np.sqrt((w[:, None]*(lth - (w[:, None]*lth).sum(0))**2).sum(0))
