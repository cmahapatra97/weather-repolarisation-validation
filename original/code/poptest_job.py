
import os, sys, time
os.environ['OMP_NUM_THREADS'] = '1'; os.environ['OPENBLAS_NUM_THREADS'] = '1'; os.environ['MKL_NUM_THREADS'] = '1'
import numpy as np, pickle
sys.path.insert(0, os.getcwd())
from scipy.stats import qmc, norm
import twin, emu, cohort
m = 9; N = 2**m
u = qmc.Sobol(d=7, scramble=True, seed=303).random_base2(m)
sd = np.array([cohort.SD[k][0] for k in ('sKr','sKs','sCaL','sNaL','sox')]); lo = np.array([cohort.SD[k][1] for k in ('sKr','sKs','sCaL','sNaL','sox')]); hi = np.array([cohort.SD[k][2] for k in ('sKr','sKs','sCaL','sNaL','sox')])
th = np.clip(np.exp(norm.ppf(np.clip(u[:, :5], 1e-6, 1-1e-6))*sd), lo, hi)
dT = -0.5 + 3.0*u[:, 5]; ros = 2.0*u[:, 6]
X = twin.mk(N, sKr=th[:,0], sKs=th[:,1], sCaL=th[:,2], sNaL=th[:,3], sox=th[:,4], dT=dT, ROS=ros, BCL=twin.bcl_of(dT))
t0 = time.time(); out = twin.run_batch(X, nbeats=60, dt=0.04); t_sim = (time.time()-t0)/N
np.savez('poptest.npz', th=th, dT=dT, ros=ros, out=out)
E = pickle.load(open('emu_model.pkl','rb'))
from threadpoolctl import threadpool_limits
big = 100000; rng = np.random.default_rng(1)
thb = np.clip(np.exp(rng.normal(0,1,(big,5))*sd), lo, hi); dTb = rng.uniform(-0.5,3,big); rb = rng.uniform(0,2,big)
with threadpool_limits(limits=1):
    t0 = time.time(); E.p_event(thb, dTb, rb); t_emu = (time.time()-t0)/big
print('direct simulation, single thread: %.4f s per (patient, exposure) | emulator ensemble + classifier, single thread: %.2e s | speed-up %.0f x' % (t_sim, t_emu, t_sim/t_emu))
np.save('timing.npy', np.array([t_sim, t_emu]))
