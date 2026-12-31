
import numpy as np, pickle, json, sys, os, time
sys.path.insert(0, os.getcwd())
import emu, assim
from threadpoolctl import threadpool_limits
E = pickle.load(open('emu_model.pkl','rb')); rng = np.random.default_rng(11)
pop = lambda n: np.exp(assim.draw_prior(n, rng))
GRID = np.linspace(np.log(0.2), np.log(2.0), 61)
def mean_lnapd(L, dT, ros):                      # ensemble-mean ln APD90 for log-multipliers L (n,5)
    return E.members_pred(np.exp(L), dT, ros).mean(0)
def reserve(th, dT, ros):
    """rho = ln(sKr / sKr*), where sKr* is the IKr multiplier at which the emulator's mean APD90 equals 500 ms (other parameters and exposure fixed)."""
    L = np.log(th); n = len(th); M = np.empty((n, len(GRID)))
    for j, g in enumerate(GRID):
        Lj = L.copy(); Lj[:, 0] = g; M[:, j] = mean_lnapd(Lj, dT, ros)
    t = np.log(500.0); rho = np.full(n, np.nan); cens = np.zeros(n, int)
    for i in range(n):
        m = M[i]; above = m >= t               # APD falls as sKr rises
        if not above[0]: cens[i] = -1; rho[i] = L[i, 0] - GRID[0]            # never reaches 500 ms within the box: lower bound on the margin
        elif above[-1]: cens[i] = 1; rho[i] = L[i, 0] - GRID[-1]             # above 500 ms even at the top of the box: upper bound
        else:
            k = np.where(above)[0][-1]; frac = (m[k] - t)/(m[k] - m[k+1]); g = GRID[k] + frac*(GRID[k+1] - GRID[k]); rho[i] = L[i, 0] - g
    return rho, cens
R = {}
with threadpool_limits(limits=1):
    t0 = time.time()
    # ---- 1. reserve margin of the population under four exposure conditions
    th = pop(3000); conds = {'cool, clean (dT 0, ROS 0)': (0., 0.), 'cool, polluted (dT 0, ROS 1)': (0., 1.), 'hot, clean (dT 3, ROS 0)': (3., 0.), 'hot, polluted (dT 3, ROS 1)': (3., 1.)}
    rho_all = {}; res = {}
    for name, (d, r) in conds.items():
        rho, cens = reserve(th, d, r); rho_all[name] = rho
        res[name] = dict(median=float(np.median(rho)), q25=float(np.quantile(rho, .25)), q75=float(np.quantile(rho, .75)), frac_event=float(np.mean(rho < 0)), frac_cens_low=float(np.mean(cens == -1)), frac_cens_high=float(np.mean(cens == 1)))
        print(name, {k: round(v, 3) for k, v in res[name].items()}, flush=True)
    R['reserve'] = res; np.savez('reserve_pop.npz', th=th, **{k.split(' (')[0].replace(', ', '_').replace(' ', '_'): v for k, v in rho_all.items()})
    print('reserve done %.0f s' % (time.time() - t0), flush=True)
    # ---- 2. Sobol / Jansen sensitivity of APD90 and P(event) over population x exposure
    N = 8192
    def sample(n): return np.column_stack([assim.draw_prior(n, rng), rng.uniform(-0.5, 2.5, n), rng.uniform(0, 2.0, n)])
    A, B = sample(N), sample(N); names = ['sKr', 'sKs', 'sCaL', 'sNaL', 'sox', 'dT', 'ROS']
    def f(X):
        th_ = np.exp(X[:, :5]); mu, sd = E.predict(th_, X[:, 5], X[:, 6]); po = E.p_other(th_, X[:, 5], X[:, 6])
        tot = np.sqrt(sd**2 + E.sig_at(mu)**2); from scipy.stats import norm
        pa = norm.sf((np.log(500.) - mu)/tot); return np.exp(mu), 1 - (1 - pa)*(1 - po)
    fA = f(A); fB = f(B); AB = []
    for i in range(7):
        X = A.copy(); X[:, i] = B[:, i]; AB.append(f(X))
    sens = {}
    for o, oname in enumerate(('APD90', 'P_event')):
        a, b = fA[o], fB[o]; V = np.var(np.concatenate([a, b])); ab = [x[o] for x in AB]
        def idx(ia, ib, iab):
            V_ = np.var(np.concatenate([ia, ib])); return (V_ - 0.5*np.mean((ib - iab)**2))/V_, 0.5*np.mean((ia - iab)**2)/V_
        s1 = np.array([idx(a, b, x)[0] for x in ab]); st = np.array([idx(a, b, x)[1] for x in ab])
        bs1, bst = [], []
        for _ in range(200):
            j = rng.integers(0, N, N); bs1.append([idx(a[j], b[j], x[j])[0] for x in ab]); bst.append([idx(a[j], b[j], x[j])[1] for x in ab])
        bs1, bst = np.array(bs1), np.array(bst)
        sens[oname] = {n_: dict(S1=float(s1[i]), S1_lo=float(np.quantile(bs1[:, i], .025)), S1_hi=float(np.quantile(bs1[:, i], .975)),
                                ST=float(st[i]), ST_lo=float(np.quantile(bst[:, i], .025)), ST_hi=float(np.quantile(bst[:, i], .975))) for i, n_ in enumerate(names)}
        print(oname, 'sum S1 = %.3f' % s1.sum(), {n_: (round(s1[i], 3), round(st[i], 3)) for i, n_ in enumerate(names)}, flush=True)
    R['sobol'] = sens; print('sobol done %.0f s' % (time.time() - t0), flush=True)
    # ---- 3. excess risk beyond additive over a (dT, ROS) grid, whole population and low-reserve quartile
    th = pop(3000); rho0, _ = reserve(th, 0., 0.); low = rho0 <= np.quantile(rho0, .25)
    DTs = np.arange(-0.5, 2.51, 0.5); ROSs = np.arange(0, 2.01, 0.5)
    P = np.zeros((len(DTs), len(ROSs), len(th)))
    for i, d in enumerate(DTs):
        for j, r in enumerate(ROSs): P[i, j] = E.p_event(th, d, r)
    i0, j0 = int(np.argmin(abs(DTs))), 0
    def surf(m):
        Rg = P[:, :, m].mean(2); S = Rg - Rg[:, [j0]] - Rg[[i0], :] + Rg[i0, j0]; return Rg, S
    Rg, S = surf(np.ones(len(th), bool)); Rl, Sl = surf(low)
    boots = []
    for _ in range(200):
        j = rng.integers(0, len(th), len(th)); Pb = P[:, :, j]; Rb = Pb.mean(2); boots.append(Rb - Rb[:, [j0]] - Rb[[i0], :] + Rb[i0, j0])
    boots = np.array(boots); Slo, Shi = np.quantile(boots, .025, 0), np.quantile(boots, .975, 0)
    np.savez('synergy_emu.npz', DTs=DTs, ROSs=ROSs, R=Rg, S=S, Slo=Slo, Shi=Shi, Rl=Rl, Sl=Sl, rho0=rho0, low=low, th=th)
    R['synergy_example'] = {'dT=2.5,ROS=1.5': dict(R=float(Rg[-1, 3]), S=float(S[-1, 3]), lo=float(Slo[-1, 3]), hi=float(Shi[-1, 3]), R_low=float(Rl[-1, 3]), S_low=float(Sl[-1, 3])),
                            'dT=0,ROS=1.5': dict(R=float(Rg[i0, 3])), 'dT=2.5,ROS=0': dict(R=float(Rg[-1, 0])), 'dT=0,ROS=0': dict(R=float(Rg[i0, 0]))}
    print(json.dumps(R['synergy_example'], indent=1)); print('R grid (rows dT -0.5..2.5, cols ROS 0..2):'); print(np.round(Rg, 3)); print('S grid:'); print(np.round(S, 3)); print('low-reserve R:'); print(np.round(Rl, 3))
    print('done %.0f s' % (time.time() - t0))
json.dump(R, open('analysis_emu.json', 'w'), indent=1)
