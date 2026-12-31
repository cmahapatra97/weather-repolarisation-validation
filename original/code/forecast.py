
import numpy as np, sys, os, pickle, json, time
sys.path.insert(0, os.getcwd())
import emu, assim, cohort, scen
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits
KINDS = ('heat_smoke', 'cold_smog')
LEADS = (0, 1, 2, 3, 4, 5)

def load_surrogate():
    th, dT, ros, out = emu.load('train'); S = assim.Surrogate().fit(None, th, dT, ros, out)
    th2, dT2, ros2, out2 = emu.load('test'); ok = out2[:, 12] == 0
    with threadpool_limits(limits=1):
        r = np.log(out2[ok, 0]) - S.ln_apd(np.log(th2[ok]), dT2[ok], ros2[ok])
    return S, float(np.std(r))

def baseline_obs(z, i, rng):
    """Wearable-like observations of patient i over the baseline days (0-7): noisy APD90 proxy, noisy core temperature, nowcast pollution exposure."""
    P, K = z['P'], z['K']; m = (P == i) & (K // 24 < 8) & (z['out'][:, 12] == 0)
    y = z['out'][m, 0] + rng.normal(0, assim.MEAS_SD_MS, m.sum()); dT_obs = z['dT_true'][m] + rng.normal(0, assim.DT_SD, m.sum())
    ros_obs = np.clip(z['rose'][K[m]] * np.exp(rng.normal(0, assim.ROS_LOGSD, m.sum())), 0, None)
    return np.clip(y, 30, None), dT_obs, ros_obs

def _one(S, sig_emu, args):
    i, seed, z = args; rng = np.random.default_rng(seed)
    with threadpool_limits(limits=1):
        y, d, r = baseline_obs(z, i, rng); draws, hist, mu, sd = assim.personalise(S, d, r, y, sig_emu, rng, n_iter=4, n=10000, ndraw=300)
    return draws, hist, mu, sd, len(y)

def stage_personalise(nj=3, kinds=None):
    S, sig_emu = load_surrogate(); print('surrogate residual SD (ln APD90, test): %.4f' % sig_emu, flush=True)
    for ki, kind in enumerate(KINDS):
        if kinds and kind not in kinds: continue
        z = dict(np.load(f'reality_{kind}.npz')); NP = len(z['th']); t0 = time.time()
        res = Parallel(n_jobs=nj)(delayed(_one)(S, sig_emu, (i, 5000 + 100*ki + i, z)) for i in range(NP))
        draws = np.stack([r[0] for r in res]); ess = np.array([r[1] for r in res]); mu = np.stack([r[2] for r in res]); sd = np.stack([r[3] for r in res]); nobs = np.array([r[4] for r in res])
        truth = np.log(z['th']); zscore = (mu - truth)/np.maximum(sd, 1e-6)
        inside90 = ((truth >= np.quantile(draws, .05, axis=1)) & (truth <= np.quantile(draws, .95, axis=1)))
        print(kind, 'personalised %d patients in %.0f s | median final ESS %.0f | nobs %d | posterior-SD / prior-SD (median per parameter) %s | coverage of true value by 90%% interval %s | RMSE of posterior mean (ln units) %s'
              % (NP, time.time()-t0, np.median(ess[:, -1]), nobs.min(), np.round(np.median(sd/assim.PSD, 0), 2), np.round(inside90.mean(0), 2), np.round(np.sqrt(np.mean((mu-truth)**2, 0)), 3)), flush=True)
        np.savez(f'post_{kind}.npz', draws=draws, ess=ess, mu=mu, sd=sd, truth=truth, nobs=nobs, sig_emu=sig_emu)

def forecast_env(z, L, M, rng):
    """Forecast ensemble for lead L days: errors in temperature, humidity, PM2.5 and ozone grow with lead."""
    env = dict(T=z['T'], RH=z['RH'], ws=z['ws'], PM=z['PM'], O3=z['O3']); n = len(env['T']); out = []
    for m in range(M):
        e = dict(env)
        if L > 0:
            sT, sR, sP = 0.5 + 0.6*L, 3.0 + 2.0*L, 0.15 + 0.08*L
            e['T'] = env['T'] + scen.ar1(rng, n, 0.97, sT); e['RH'] = np.clip(env['RH'] + scen.ar1(rng, n, 0.97, sR), 5, 100)
            e['PM'] = env['PM']*np.exp(scen.ar1(rng, n, 0.97, sP) - sP**2/2); e['O3'] = env['O3']*np.exp(scen.ar1(rng, n, 0.97, sP) - sP**2/2)
        dTe, rose, AT = scen.exposure(e); out.append((dTe, rose, AT, e['PM']))
    return [np.stack([o[j] for o in out]) for j in range(4)]       # each (M, hours): dTe, rose, AT, PM

def stage_forecast(D=40, M=10, nj=3, kinds=None):
    E = pickle.load(open('emu_model.pkl', 'rb')); rngp = np.random.default_rng(99)
    heat_gain = 0.15
    for ki, kind in enumerate(KINDS):
        if kinds and kind not in kinds: continue
        z = dict(np.load(f'reality_{kind}.npz')); po = dict(np.load(f'post_{kind}.npz')); NP = len(z['th']); P, K = z['P'], z['K']
        tgt = (K // 24 >= 12) & (K // 24 <= 17); rows = np.where(tgt)[0]; Pt, Kt = P[rows], K[rows]; nT = len(rows) // NP
        y = emu.event(z['out'][rows]).astype(int)
        rng = np.random.default_rng(777 + ki); fe = {L: forecast_env(z, L, 1 if L == 0 else M, rng) for L in LEADS}
        pr = np.exp(assim.draw_prior(200, rngp))                                                    # prior draws for the population twin
        res = {name: np.zeros((len(LEADS), len(rows))) for name in ('pers', 'pop', 'nopoll')}; feat = np.zeros((len(LEADS), len(rows), 2)); t0 = time.time()
        def job(i, L):
            sel = np.where(Pt == i)[0]; Kk = Kt[sel]; dTe, rose, AT, PM = fe[L]; Mm = dTe.shape[0]
            thd = np.exp(po['draws'][i][rngp.choice(300, D, replace=False)])
            d_ = dTe[:, Kk]; r_ = rose[:, Kk]; rn_ = heat_gain*np.clip(d_, 0, None)                  # (Mm, nT)
            def run(th_, dd, rr):
                nd, nm, nt = len(th_), dd.shape[0], dd.shape[1]
                X = np.repeat(th_, nm*nt, 0); a = np.tile(np.repeat(dd, 1, 0).ravel(), nd); b = np.tile(rr.ravel(), nd)
                with threadpool_limits(limits=1): p = E.p_event(X, a, b)
                return p.reshape(nd, nm, nt).mean((0, 1))
            return i, L, sel, run(thd, d_, r_), run(thd, d_, rn_)
        jobs = Parallel(n_jobs=nj)(delayed(job)(i, L) for i in range(NP) for L in LEADS)
        for i, L, sel, p1, p2 in jobs: res['pers'][LEADS.index(L), sel] = p1; res['nopoll'][LEADS.index(L), sel] = p2
        for li, L in enumerate(LEADS):                                                               # population twin and LR features depend on (time) only
            dTe, rose, AT, PM = fe[L]; ut = np.unique(Kt)
            for k in ut:
                msk = Kt == k
                X = np.repeat(pr, dTe.shape[0], 0); a = np.tile(dTe[:, k], len(pr)); b = np.tile(rose[:, k], len(pr))
                with threadpool_limits(limits=1): res['pop'][li, msk] = E.p_event(X, a, b).mean()
                feat[li, msk, 0] = AT[:, k].mean(); feat[li, msk, 1] = PM[:, k].mean()
        print(kind, 'forecast %d targets x %d leads | wall %.0f s | event prevalence %.3f' % (len(rows), len(LEADS), time.time()-t0, y.mean()), flush=True)
        np.savez(f'fc_{kind}.npz', rows=rows, P=Pt, K=Kt, y=y, feat=feat, **res)

if __name__ == '__main__':
    st = sys.argv[1]
    kk = sys.argv[3].split(',') if len(sys.argv) > 3 else None
    if st == 'personalise': stage_personalise(int(sys.argv[2]) if len(sys.argv) > 2 else 3, kk)
    if st == 'forecast': stage_forecast(nj=int(sys.argv[2]) if len(sys.argv) > 2 else 3, kinds=kk)
