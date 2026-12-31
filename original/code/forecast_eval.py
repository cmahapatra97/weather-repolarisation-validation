
import numpy as np, sys, os, json, time
os.environ.setdefault('OMP_NUM_THREADS', '1')
sys.path.insert(0, os.getcwd())
import emu, assim, forecast
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
KINDS = forecast.KINDS; LEADS = forecast.LEADS; NB = 500
def ece(y, p, nb=10):
    q = np.quantile(p, np.linspace(0, 1, nb + 1)); b = np.clip(np.searchsorted(q, p, side='right') - 1, 0, nb - 1)
    return float(sum(abs(y[b == i].mean() - p[b == i].mean()) * np.mean(b == i) for i in range(nb) if np.any(b == i)))
def metrics(y, p):
    prev = y.mean(); br = float(np.mean((p - y)**2)); ref = prev * (1 - prev)
    return dict(auc=float(roc_auc_score(y, p)) if 0 < prev < 1 else float('nan'), brier=br, bss=float(1 - br / ref) if ref > 0 else float('nan'), ece=ece(y, p))
def cluster_boot(y, p, pid, rng, nb=NB):
    ids = np.unique(pid); groups = [np.where(pid == i)[0] for i in ids]; A, B = [], []
    for _ in range(nb):
        s = np.concatenate([groups[j] for j in rng.integers(0, len(ids), len(ids))]); yy, pp = y[s], p[s]
        if 0 < yy.mean() < 1: m = metrics(yy, pp); A.append(m['auc']); B.append(m['bss'])
    return np.quantile(A, [.025, .975]).tolist(), np.quantile(B, [.025, .975]).tolist()
def lr_features(AT, PM, bapd=None):
    f = [AT, AT**2, PM, AT * PM]
    if bapd is not None: f += [bapd, bapd * PM, bapd * AT]
    return np.column_stack(f)
# ---------- logistic-regression baselines, trained on the separate 'trainep' episodes with forecast-like features at each lead
def train_lr():
    rng = np.random.default_rng(4242); rows = {L: dict(X1=[], X2=[], y=[]) for L in LEADS}
    for ki, kind in enumerate(KINDS):
        z = dict(np.load(f'trainep_{kind}.npz')); NP = len(z['th']); P, K = z['P'], z['K']; day = K // 24; tgt = (day >= 12) & (day <= 17); r = np.where(tgt)[0]
        y = emu.event(z['out'][r]).astype(int)
        bapd = np.array([forecast.baseline_obs(z, i, rng)[0].mean() for i in range(NP)])[P[r]]
        fe = {L: forecast.forecast_env(z, L, 1 if L == 0 else 10, rng) for L in LEADS}
        for L in LEADS:
            dTe, rose, AT, PM = fe[L]; a = AT[:, K[r]].mean(0); pm = PM[:, K[r]].mean(0)
            rows[L]['X1'].append(lr_features(a, pm)); rows[L]['X2'].append(lr_features(a, pm, bapd)); rows[L]['y'].append(y)
    models = {}
    for L in LEADS:
        y = np.concatenate(rows[L]['y']); m = {}
        for nm, key in (('lr', 'X1'), ('lr_base', 'X2')):
            X = np.vstack(rows[L][key]); sc = StandardScaler().fit(X); clf = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(X), y); m[nm] = (sc, clf)
        models[L] = m
    return models, int(len(y)), int(y.sum())
def main():
    t0 = time.time(); models, ntr, nev = train_lr(); print('LR training rows per lead %d, events %d' % (ntr, nev), flush=True)
    rng = np.random.default_rng(55); R = {'kinds': {}, 'train_rows': ntr, 'train_events': nev}; POOL = {L: dict(y=[], pid=[], **{m: [] for m in ('pers', 'pop', 'nopoll', 'lr', 'lr_base')}) for L in LEADS}
    ALERT = {}
    for ki, kind in enumerate(KINDS):
        fc = dict(np.load(f'fc_{kind}.npz')); z = dict(np.load(f'reality_{kind}.npz')); cf = dict(np.load(f'cf_{kind}.npz')); NP = len(z['th'])
        y = fc['y']; pid = fc['P']; K = fc['K']; r = fc['rows']
        bapd = np.array([forecast.baseline_obs(z, i, rng)[0].mean() for i in range(NP)])[pid]
        P = {}
        for L in LEADS:
            li = LEADS.index(L); a = fc['feat'][li, :, 0]; pm = fc['feat'][li, :, 1]
            P[L] = dict(pers=fc['pers'][li], pop=fc['pop'][li], nopoll=fc['nopoll'][li])
            for nm, key, X in (('lr', 'lr', lr_features(a, pm)), ('lr_base', 'lr_base', lr_features(a, pm, bapd))):
                sc, clf = models[L][nm]; P[L][key] = clf.predict_proba(sc.transform(X))[:, 1]
        kr = dict(prev=float(y.mean()), n_rows=int(len(y)), n_events=int(y.sum()), leads={})
        for L in LEADS:
            kr['leads'][L] = {}
            for nm, p in P[L].items():
                m = metrics(y, p); m['auc_ci'], m['bss_ci'] = cluster_boot(y, p, pid, rng); kr['leads'][L][nm] = m
            POOL[L]['y'].append(y); POOL[L]['pid'].append(pid + 1000 * ki)
            for nm in ('pers', 'pop', 'nopoll', 'lr', 'lr_base'): POOL[L][nm].append(P[L][nm])
        # ---- alert analysis at lead 1 with counterfactual simulations
        ev_cf = {name: emu.event(cf[name]).astype(int) for name in cf if name != 'sel'}
        al = {}
        for name, ycf in ev_cf.items():
            ben = y - ycf; tot = int(ben.sum()); al[name] = dict(events=int(y.sum()), cf_events=int(ycf.sum()), net_averted_all=tot, methods={})
            for f in (0.05, 0.1, 0.2, 0.3):
                k = int(round(f * len(y))); al[name]['methods'][str(f)] = {}
                for nm in ('pers', 'pop', 'nopoll', 'lr', 'lr_base', 'oracle', 'random'):
                    if nm == 'oracle': sel = np.argsort(-ben - 1e-9 * rng.random(len(ben)), kind='stable')[:k]; av = float(ben[sel].sum())
                    elif nm == 'random': av = float(f * ben.sum())
                    else: sel = np.argsort(-(P[1][nm] + 1e-9 * rng.random(len(y))), kind='stable')[:k]; av = float(ben[sel].sum())
                    al[name]['methods'][str(f)][nm] = dict(averted=av, per100=100 * av / k, share=(av / ben.sum() if ben.sum() != 0 else float('nan')))
        kr['alerts'] = al; R['kinds'][kind] = kr
        print(kind, 'prevalence %.3f (%d/%d)' % (kr['prev'], kr['n_events'], kr['n_rows']), flush=True)
        for L in LEADS: print('  lead', L, {nm: (round(m['auc'], 3), round(m['bss'], 2)) for nm, m in kr['leads'][L].items()}, flush=True)
        for name, a in al.items(): print('  counterfactual', name, 'events', a['events'], '->', a['cf_events'], '| top 10% alert per-100 averted:', {nm: round(v['per100'], 1) for nm, v in a['methods']['0.1'].items()}, flush=True)
    R['pooled'] = {}
    for L in LEADS:
        y = np.concatenate(POOL[L]['y']); pid = np.concatenate(POOL[L]['pid']); R['pooled'][L] = {}
        for nm in ('pers', 'pop', 'nopoll', 'lr', 'lr_base'):
            p = np.concatenate(POOL[L][nm]); m = metrics(y, p); m['auc_ci'], m['bss_ci'] = cluster_boot(y, p, pid, rng); R['pooled'][L][nm] = m
        print('pooled lead', L, {nm: (round(m['auc'], 3), round(m['bss'], 2), [round(c, 3) for c in m['auc_ci']]) for nm, m in R['pooled'][L].items()}, flush=True)
    json.dump(R, open('forecast_eval.json', 'w'), indent=1); print('done %.0f s' % (time.time() - t0))
if __name__ == '__main__': main()
