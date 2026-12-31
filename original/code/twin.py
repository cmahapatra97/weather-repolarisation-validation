
import ctypes, numpy as np, os
_here = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
lib = ctypes.CDLL(os.path.join(_here, 'tp06y.so'))
dp = ctypes.POINTER(ctypes.c_double)
lib.run_batch.argtypes=[ctypes.c_int,dp,dp,ctypes.c_int,ctypes.c_double,dp,dp]; lib.run_batch.restype=None
lib.sim_one.argtypes=[dp,dp,ctypes.c_int,ctypes.c_double,dp,dp,dp,dp,dp]; lib.sim_one.restype=None
NS, NIN, NOUT = 21, 32, 24
IN = {'sKr': 0, 'sKs': 1, 'sK1': 2, 'sCaL': 3, 'sto': 4, 'sNa': 5, 'sNaL': 6, 'sox': 7, 'dT': 8, 'ROS': 9, 'BCL': 10, 'ct': 11, 'Ko': 12,
      'qNa': 13, 'qCaL': 14, 'qto': 15, 'qKr': 16, 'qKs': 17, 'qg': 18, 'qpump': 19, 'qrel': 20, 'kNaL': 21, 'kCaL': 22, 'kleak': 23, 'gNaL0': 24, 'qgKr': 25}
OUT = {'APD90': 0, 'APD50': 1, 'APD30': 2, 'Vrest': 3, 'Vpeak': 4, 'dVdt': 5, 'CaMax': 6, 'CaMin': 7, 'SRmax': 8, 'Nai': 9, 'EAD': 10, 'EADamp': 11,
       'fail': 12, 'alt': 13, 'tri': 14, 'tEAD': 15, 'EADn': 16, 'Ki': 17, 'Cass': 20}
# nominal parameters (Q10s from the literature summary; late-INa and ROS slopes are assumptions, sampled in the UQ analysis)
NOM = dict(sK1=1., sto=1., sNa=1., ct=1, Ko=5.4, qNa=2.0, qCaL=2.2, qto=3.0, qKr=3.0, qKs=3.0, qg=1.4, qpump=2.0, qrel=2.0,
           gNaL0=0.0075, kNaL=3.0, kCaL=0.4, kleak=2.0, qgKr=0.0)
DEF = {k: 0.0 for k in IN}
DEF.update(dict(sKr=1., sKs=1., sCaL=1., sNaL=1., sox=1., dT=0., ROS=0., BCL=1000.), **NOM)
S_M = np.load(os.path.join(_here, 'state_M.npy'))
HR0, HRSLOPE = 60.0, 8.5      # bpm; bpm per degC (fever study, Karjalainen & Viitasalo 1986)
APD_EVENT = 500.0             # ms, cell-level proxy of the QTc>=500 ms alert threshold
def bcl_of(dT): return 60000.0/(HR0 + HRSLOPE*np.asarray(dT, float))
def mk(n=1, **kw):
    a = np.zeros((n, NIN)); d = dict(DEF); d.update({k: v for k, v in kw.items() if np.isscalar(v)})
    for k, v in d.items(): a[:, IN[k]] = v
    for k, v in kw.items():
        if not np.isscalar(v): a[:, IN[k]] = np.asarray(v)
    return a
def run_batch(X, s0=None, nbeats=60, dt=0.04):
    s0 = S_M if s0 is None else s0
    X = np.ascontiguousarray(X, float); n = len(X); s0 = np.ascontiguousarray(s0, float)
    out = np.zeros((n, NOUT)); P = lambda a: a.ctypes.data_as(dp)
    lib.run_batch(n, P(X), P(s0), nbeats, dt, P(out), None)
    return out
