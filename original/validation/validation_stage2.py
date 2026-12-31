# Stage 2: interaction tests I1-I3. Settings chosen by the rule in validation_prespec_amendment1.md, item 4.
import os, sys, time, json, numpy as np
os.environ['OMP_NUM_THREADS'] = '4'
sys.path.insert(0, os.getcwd())
import twin, assim
t0 = time.time()
S1 = json.load(open('validation_stage1.json'))['A3']
base = S1['base']['apd_mean']
# break-even rule on dT = 3, fixed BCL
f3s = [0.8, 0.6, 0.4, 0.2, 0.1]; dkos = [-1.0, -1.5, -2.0]
f3_pick = next((f for f in f3s if S1[f'dT3.0_fixed_f3_{f}']['dAPD_paired_mean'] >= 0), f3s[-1]); f3_reached = any(S1[f'dT3.0_fixed_f3_{f}']['dAPD_paired_mean'] >= 0 for f in f3s)
dko_pick = next((d for d in dkos if S1[f'dT3.0_fixed_dKo_{d}']['dAPD_paired_mean'] >= 0), dkos[-1]); dko_reached = any(S1[f'dT3.0_fixed_dKo_{d}']['dAPD_paired_mean'] >= 0 for d in dkos)
# "largest f3 with effect >= 0": f3s run from high to low, so first hit is the largest f3
print('picked f3', f3_pick, 'reached', f3_reached, '| picked dKo', dko_pick, 'reached', dko_reached, flush=True)
settings = {'nominal': dict(hr=8.5), 'nominal_noHR': dict(hr=0.0), f'f3_{f3_pick}': dict(hr=8.5, f3=f3_pick), f'dKo_{dko_pick}': dict(hr=8.5, dko=dko_pick)}
rng = np.random.default_rng(31); TH = np.exp(assim.draw_prior(96, rng))
def sim(dT, ROS, thx, st):
    N = len(thx); kw = {}
    if 'f3' in st: kw['qgKr'] = st['f3'] ** (10 / 3)
    if 'dko' in st: kw['Ko'] = 5.4 + st['dko'] * (dT / 3.0)
    X = twin.mk(N, sKr=thx[:, 0], sKs=thx[:, 1], sCaL=thx[:, 2], sNaL=thx[:, 3], sox=thx[:, 4], dT=dT, ROS=ROS, BCL=60000.0 / (60.0 + st['hr'] * dT), **kw)
    return twin.run_batch(X, nbeats=60, dt=0.04)
condsB = [(0, 0), (1, 0), (1, 0.15), (0, 0.2), (1, 0.35), (1, 0.6), (1, 0.8)]
condsC = [(0, 0), (0, 1.5), (2.5, 0), (2.5, 1.5)]
RES = {'picked': dict(f3=f3_pick, f3_reached=f3_reached, dKo=dko_pick, dKo_reached=dko_reached), 'settings': {}}; RAW = {}
for name, st in settings.items():
    B = {c: sim(c[0], c[1], TH[:48], st) for c in condsB}
    C = {c: sim(c[0], c[1], TH, st) for c in condsC}
    for c, o in B.items(): RAW[f'B_{name}_{c[0]}_{c[1]}'] = o
    for c, o in C.items(): RAW[f'C_{name}_{c[0]}_{c[1]}'] = o
    RES['settings'][name] = dict(st=st); print(name, 'done %.0f s' % (time.time() - t0), flush=True)
    np.savez_compressed('validation_stage2_raw.npz', th=TH, **RAW)
json.dump(RES, open('validation_stage2_meta.json', 'w'), indent=1)
print('ALL DONE %.0f s' % (time.time() - t0))
