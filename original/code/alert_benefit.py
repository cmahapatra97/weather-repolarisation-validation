
import numpy as np, sys, os, json, time, pickle
os.environ.setdefault('OMP_NUM_THREADS', '1')
sys.path.insert(0, os.getcwd())
import emu, assim, forecast, forecast_eval as fe_
from threadpoolctl import threadpool_limits
KINDS = forecast.KINDS; LEAD = 1; D = 40; M = 10; FR = 0.5      # post hoc: twin- and regression-based ranking by predicted benefit of halving pollution exposure
FR_LIST = (0.05, 0.1, 0.2, 0.3); NB = 1000
def main():
    t0 = time.time(); models, ntr, nev = fe_.train_lr(); E = pickle.load(open('emu_model.pkl', 'rb')); R = {}
    for ki, kind in enumerate(KINDS):
        z = dict(np.load(f'reality_{kind}.npz')); po = dict(np.load(f'post_{kind}.npz')); fc = dict(np.load(f'fc_{kind}.npz')); cf = dict(np.load(f'cf_{kind}.npz'))
        NP = len(z['th']); y = fc['y']; pid = fc['P']; Kt = fc['K']; li = forecast.LEADS.index(LEAD); n = len(y)
        rng = np.random.default_rng(900 + ki); rngp = np.random.default_rng(321 + ki)
        dTe, rose, AT, PM = forecast.forecast_env(z, LEAD, M, rng)
        # twin: personalised posterior draws, forecast ensemble, same draws for baseline and counterfactual exposure
        def run(th_, dd, rr):
            nd, nm, nt = len(th_), dd.shape[0], dd.shape[1]; X = np.repeat(th_, nm * nt, 0); a = np.tile(dd.ravel(), nd); b = np.tile(rr.ravel(), nd)
            with threadpool_limits(limits=1): p = E.p_event(X, a, b)
            return p.reshape(nd, nm, nt).mean((0, 1))
        p_tw0 = np.zeros(n); p_tw1 = np.zeros(n)
        for i in range(NP):
            sel = np.where(pid == i)[0]; Kk = Kt[sel]; thd = np.exp(po['draws'][i][rngp.choice(300, D, replace=False)])
            p_tw0[sel] = run(thd, dTe[:, Kk], rose[:, Kk]); p_tw1[sel] = run(thd, dTe[:, Kk], FR * rose[:, Kk])
        # population twin: prior draws only
        pr = np.exp(assim.draw_prior(200, rngp)); p_pp0 = np.zeros(n); p_pp1 = np.zeros(n)
        for k in np.unique(Kt):
            msk = Kt == k; X = np.repeat(pr, M, 0); a = np.tile(dTe[:, k], len(pr))
            with threadpool_limits(limits=1):
                p_pp0[msk] = E.p_event(X, a, np.tile(rose[:, k], len(pr))).mean(); p_pp1[msk] = E.p_event(X, a, FR * np.tile(rose[:, k], len(pr))).mean()
        # regression baselines: features from the forecast ensemble means; pollution halved by halving the PM2.5 feature
        rng_b = np.random.default_rng(2026 + ki); bapd = np.array([forecast.baseline_obs(z, i, rng_b)[0].mean() for i in range(NP)])[pid]
        a_ = fc['feat'][li, :, 0]; pm_ = fc['feat'][li, :, 1]; P = {}
        for nm in ('lr', 'lr_base'):
            sc, clf = models[LEAD][nm]; mk = (lambda pm: fe_.lr_features(a_, pm)) if nm == 'lr' else (lambda pm: fe_.lr_features(a_, pm, bapd))
            P[nm] = (clf.predict_proba(sc.transform(mk(pm_)))[:, 1], clf.predict_proba(sc.transform(mk(FR * pm_)))[:, 1])
        score = {'twin_risk': fc['pers'][li], 'twin_benefit': p_tw0 - p_tw1, 'pop_risk': fc['pop'][li], 'pop_benefit': p_pp0 - p_pp1,
                 'lr_risk': P['lr'][0], 'lr_benefit': P['lr'][0] - P['lr'][1], 'lr_base_risk': P['lr_base'][0], 'lr_base_benefit': P['lr_base'][0] - P['lr_base'][1]}
        ycf = emu.event(cf['ros_half']).astype(int); ben = y - ycf; tie = rng.random(n) * 1e-12
        out = dict(events=int(y.sum()), cf_events=int(ycf.sum()), n=int(n), corr_pred_vs_real={}, res={})
        out['twin_p_mean_base'] = float(p_tw0.mean()); out['twin_p_mean_cf'] = float(p_tw1.mean()); out['obs_rate_base'] = float(y.mean()); out['obs_rate_cf'] = float(ycf.mean())
        for nm, s in score.items(): out['corr_pred_vs_real'][nm] = float(np.corrcoef(s, ben)[0, 1])
        groups = [np.where(pid == j)[0] for j in range(NP)]; bs = [np.concatenate([groups[j] for j in rng.integers(0, NP, NP)]) for _ in range(NB)]
        def per100(s, f, idx=None):
            if idx is None: idx = np.arange(n)
            k = int(round(f * len(idx))); sel = np.argsort(-(s[idx] + tie[idx]), kind='stable')[:k]; return 100 * ben[idx][sel].sum() / k
        for f in FR_LIST:
            r = {}
            for nm, s in list(score.items()) + [('oracle', ben.astype(float))]:
                v = per100(s, f); b = np.array([per100(s, f, ix) for ix in bs]) if f == 0.1 and nm in ('twin_risk', 'twin_benefit', 'lr_base_benefit', 'lr_base_risk', 'oracle') else None
                r[nm] = dict(per100=float(v), ci=(np.quantile(b, [.025, .975]).tolist() if b is not None else None))
            r['random'] = dict(per100=float(100 * ben.sum() / n), ci=None); out['res'][str(f)] = r
        R[kind] = out
        print(kind, 'events %d -> %d; mean twin p base %.3f cf %.3f' % (out['events'], out['cf_events'], out['twin_p_mean_base'], out['twin_p_mean_cf']), flush=True)
        print('  corr(pred benefit or risk, realised benefit):', {k: round(v, 2) for k, v in out['corr_pred_vs_real'].items()}, flush=True)
        for f in FR_LIST: print('  top %d%%:' % (100 * f), {k: round(v['per100'], 1) for k, v in out['res'][str(f)].items()}, flush=True)
    json.dump(R, open('alert_benefit.json', 'w'), indent=1); print('done %.0f s' % (time.time() - t0))
if __name__ == '__main__': main()
