
# Stage 2 analysis: scores I1-I3 from validation_stage2_raw.npz (no refitting; all settings were fixed by the amendment rule)
import json, numpy as np
meta = json.load(open('validation_stage2_meta.json')); raw = np.load('validation_stage2_raw.npz')
rng = np.random.default_rng(7); NB = 4000
condsB = [(0, 0), (1, 0), (1, 0.15), (0, 0.2), (1, 0.35), (1, 0.6), (1, 0.8)]
condsC = [(0, 0), (0, 1.5), (2.5, 0), (2.5, 1.5)]
key = lambda p, n, c: f'{p}_{n}_{c[0]}_{c[1]}'
def ev(o): return ((np.nan_to_num(o[:, 0], nan=0.0) >= 500) | (o[:, 10] > 0) | (o[:, 12] > 0)).astype(float)
def ci(x): return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
BETAS = [0.003, 0.01, 0.03]
OUT = {'picked': meta['picked'], 'settings': {}}
for name in meta['settings']:
    B = {c: raw[key('B', name, c)] for c in condsB}; C = {c: raw[key('C', name, c)] for c in condsC}
    ok = np.ones(48, bool)
    for c, o in B.items(): ok &= np.isfinite(o[:, 0]) & (o[:, 12] == 0) & (o[:, 10] == 0)
    n_ok = int(ok.sum()); R = {'n_complete_B': n_ok, 'n_B': 48}
    apd = {c: B[c][ok, 0] for c in condsB}
    for g, (c10, c11) in {0.15: ((1, 0.15), (1, 0.35)), 0.6: ((1, 0.6), (1, 0.8))}.items():
        A00, A10, A01, A11 = apd[(0, 0)], apd[c10], apd[(0, 0.2)], apd[c11]
        da, db, dd = A10 - A00, A01 - A00, A11 - A10 - A01 + A00
        idx = rng.integers(0, n_ok, (NB, n_ok))
        a_b, b_b, d_b = da[idx].mean(1), db[idx].mean(1), dd[idx].mean(1)
        res = {'a_ms': float(da.mean()), 'a_ci': ci(a_b), 'b_ms': float(db.mean()), 'b_ci': ci(b_b), 'delta_ms': float(dd.mean()), 'delta_ci': ci(d_b)}
        for beta in BETAS:
            f = lambda a, b, d: np.exp(beta * (a + b + d)) - np.exp(beta * a) - np.exp(beta * b) + 1
            res[f'RERI_beta{beta}'] = {'est': float(f(da.mean(), db.mean(), dd.mean())), 'ci': ci(f(a_b, b_b, d_b))}
        R[f'g{g}'] = res
    # heat alone with no ROS pathway (1,0): effect of temperature on APD at epi-scale
    d10 = (apd[(1, 0)] - apd[(0, 0)]); R['heat_dT1_noROS_ms'] = float(d10.mean())
    # Part C: event probability at the large exposures (96 patients)
    e = {c: ev(C[c]) for c in condsC}; N = len(e[(0, 0)])
    S_i = e[(2.5, 1.5)] - e[(2.5, 0)] - e[(0, 1.5)] + e[(0, 0)]
    idx = rng.integers(0, N, (NB, N))
    Rr = {str(c): float(e[c].mean()) for c in condsC}
    heatmain = e[(2.5, 0)] - e[(0, 0)]; pmmain = e[(0, 1.5)] - e[(0, 0)]
    R['C'] = {'R': Rr, 'N': N, 'S': float(S_i.mean()), 'S_ci': ci(S_i[idx].mean(1)), 'heat_main': float(heatmain.mean()), 'heat_main_ci': ci(heatmain[idx].mean(1)), 'pm_main': float(pmmain.mean()), 'pm_main_ci': ci(pmmain[idx].mean(1)),
              'apd_heat_main_ms': float(np.nanmean(C[(2.5, 0)][:, 0] - C[(0, 0)][:, 0])), 'apd_pm_main_ms': float(np.nanmean(C[(0, 1.5)][:, 0] - C[(0, 0)][:, 0]))}
    OUT['settings'][name] = R
json.dump(OUT, open('validation_stage2.json', 'w'), indent=1)
for name, R in OUT['settings'].items():
    print('==', name, 'complete-case B:', R['n_complete_B'], '/', R['n_B'], '| heat dT=1 (no ROS) dAPD %.1f ms' % R['heat_dT1_noROS_ms'])
    for g in ('g0.15', 'g0.6'):
        r = R[g]; print(' ', g, 'a=%.1f [%.1f,%.1f]  b=%.1f [%.1f,%.1f]  delta=%.2f [%.2f,%.2f]' % (r['a_ms'], *r['a_ci'], r['b_ms'], *r['b_ci'], r['delta_ms'], *r['delta_ci']))
        print('     RERI', {bt: '%.5f [%.5f,%.5f]' % (r[f'RERI_beta{bt}']['est'], *r[f'RERI_beta{bt}']['ci']) for bt in BETAS})
    c = R['C']; print('  Part C: R =', c['R'], '| S = %.3f [%.3f, %.3f]' % (c['S'], *c['S_ci']), '| heat main %.3f [%.3f,%.3f]' % (c['heat_main'], *c['heat_main_ci']), '| PM main %.3f [%.3f,%.3f]' % (c['pm_main'], *c['pm_main_ci']), '| dAPD heat %.1f, PM %.1f ms' % (c['apd_heat_main_ms'], c['apd_pm_main_ms']))
