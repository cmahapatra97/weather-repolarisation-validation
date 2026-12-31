
import sys, os, time
os.environ['OMP_NUM_THREADS'] = '3'
import numpy as np
sys.path.insert(0, os.getcwd())
import twin, cohort
t0 = time.time()
for kind in ('heat_smoke', 'cold_smog'):
    z = np.load(f'reality_{kind}.npz'); P, K = z['P'], z['K']; day = K // 24; sel = (day >= 12) & (day <= 17)
    S = {k[2:]: z[k] for k in z.files if k.startswith('s_')}
    modes = {'ros_half': (1.0, 0.5)} | ({'cool_half': (0.5, 1.0)} if kind == 'heat_smoke' else {})
    res = {}
    for name, (fT, fR) in modes.items():
        p = P[sel]; dT = fT*z['dT_true'][sel]; ros = fR*z['ros_true'][sel]; th = z['th']
        X = twin.mk(len(p), sKr=th[p,0], sKs=th[p,1], sCaL=th[p,2], sNaL=th[p,3], sox=th[p,4], dT=dT, ROS=ros, BCL=twin.bcl_of(dT), **{k: v[p] for k, v in S.items()})
        res[name] = twin.run_batch(X, nbeats=60, dt=0.04); print(kind, name, len(p), 'sims | wall %.0f s' % (time.time()-t0), flush=True)
    np.savez(f'cf_{kind}.npz', sel=sel, **res)
print('DONE')
