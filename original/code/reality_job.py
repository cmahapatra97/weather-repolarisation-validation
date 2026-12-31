
import sys, os, time
os.environ['OMP_NUM_THREADS'] = '3'
import numpy as np
sys.path.insert(0, os.getcwd())
import twin, scen, cohort
def run_cohort(tag, seed, NP, scen_seed0):
    th, struct, gT, gR = cohort.make_cohort(seed, NP); P, K = cohort.instances(NP); t0 = time.time()
    for si, kind in enumerate(('heat_smoke', 'cold_smog')):
        env = scen.scenario(kind, cohort.NDAYS, seed=scen_seed0+si, t0=cohort.T0); dTe, rose, AT = scen.exposure(env)
        dT_true = gT[P]*dTe[K]; ros_true = gR[P]*rose[K]
        X = twin.mk(len(P), sKr=th[P,0], sKs=th[P,1], sCaL=th[P,2], sNaL=th[P,3], sox=th[P,4], dT=dT_true, ROS=ros_true, BCL=twin.bcl_of(dT_true), **{k: v[P] for k, v in struct.items()})
        out = twin.run_batch(X, nbeats=60, dt=0.04)
        ev = (out[:,0]>=twin.APD_EVENT)|(out[:,10]>0)|(out[:,12]>0)
        print(tag, kind, len(P), 'sims | wall %.0f s | event frac %.3f | EAD %.4f fail %.4f | APD90 pctl 5/50/95 %s' % (time.time()-t0, ev.mean(), (out[:,10]>0).mean(), (out[:,12]>0).mean(), np.percentile(out[:,0],[5,50,95]).round().tolist()), flush=True)
        np.savez(f'{tag}_{kind}.npz', th=th, gT=gT, gR=gR, **{('s_'+k): v for k, v in struct.items()}, idx=cohort.instances(NP)[1], P=P, K=K, dT_true=dT_true, ros_true=ros_true, out=out,
                 T=env['T'], RH=env['RH'], ws=env['ws'], PM=env['PM'], O3=env['O3'], dTe=dTe, rose=rose, AT=AT)
run_cohort('reality', 777, 48, 100)
run_cohort('trainep', 888, 16, 300)
print('DONE')
