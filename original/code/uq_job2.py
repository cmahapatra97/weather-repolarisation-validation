
import os, sys, time
os.environ['OMP_NUM_THREADS'] = '2'
import numpy as np
sys.path.insert(0, os.getcwd())
import twin, assim
rng = np.random.default_rng(31); N = 32
th = np.exp(assim.draw_prior(N, rng))
conds = [(0., 0.), (0., 1.5), (2.5, 0.), (2.5, 1.5)]
SLOPE0 = 8.5
PAR = {'qNa': (1.5, 2.5), 'qCaL': (1.8, 2.6), 'qto': (2.0, 4.0), 'qKr': (2.0, 4.0), 'qKs': (2.0, 4.0), 'qg': (1.2, 1.6),
       'qpump': (1.5, 3.0), 'qrel': (1.5, 3.0), 'gNaL0': (0.00375, 0.015), 'kNaL': (1.5, 6.0), 'kCaL': (0.2, 0.8),
       'kleak': (1.0, 4.0), 'hr_slope': (5.0, 12.0)}
settings = [('nominal', None, None)]
for k, (lo, hi) in PAR.items(): settings += [(k + '_lo', k, lo), (k + '_hi', k, hi)]
names = [s[0] for s in settings]; t0 = time.time()
z0 = np.load('uq.npz'); allout = list(z0['out']); assert np.allclose(z0['th'], th) and list(z0['names']) == names[:len(allout)]; ndone = len(allout); print('resuming after', ndone, 'settings', flush=True)
for name, k, v in settings[ndone:]:
    kw = {}; slope = SLOPE0
    if k == 'hr_slope': slope = v
    elif k is not None: kw[k] = v
    outs = []
    for d, r in conds:
        X = twin.mk(N, sKr=th[:, 0], sKs=th[:, 1], sCaL=th[:, 2], sNaL=th[:, 3], sox=th[:, 4], dT=d, ROS=r, BCL=60000.0 / (60.0 + slope * d), **kw)
        outs.append(twin.run_batch(X, nbeats=60, dt=0.04))
    allout.append(np.stack(outs))
    np.savez('uq.npz', th=th, conds=np.array(conds), names=np.array(names[:len(allout)]), out=np.stack(allout))
    print(name, 'done %.0f s' % (time.time() - t0), flush=True)
print('DONE')
