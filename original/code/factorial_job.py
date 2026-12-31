
import os, sys, time
os.environ['OMP_NUM_THREADS'] = '2'
import numpy as np
sys.path.insert(0, os.getcwd())
import twin, assim
rng = np.random.default_rng(21); N = 400
th = np.exp(assim.draw_prior(N, rng)); conds = [(0., 0.), (0., 1.5), (2.5, 0.), (2.5, 1.5)]
outs = []; t0 = time.time()
for d, r in conds:
    X = twin.mk(N, sKr=th[:,0], sKs=th[:,1], sCaL=th[:,2], sNaL=th[:,3], sox=th[:,4], dT=d, ROS=r, BCL=twin.bcl_of(d))
    outs.append(twin.run_batch(X, nbeats=60, dt=0.04)); print('cond', d, r, 'done %.0f s' % (time.time()-t0), flush=True)
np.savez('factorial.npz', th=th, conds=np.array(conds), out=np.stack(outs))
for (d, r), o in zip(conds, outs):
    ev = (o[:,0]>=500)|(o[:,10]>0)|(o[:,12]>0)
    print('dT %.1f ROS %.1f: APD90 pctl 5/50/95 %s | event frac %.4f | EAD %d fail %d' % (d, r, np.percentile(o[:,0],[5,50,95]).round(0), ev.mean(), (o[:,10]>0).sum(), (o[:,12]>0).sum()))
