
import os, sys
os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np
sys.path.insert(0, os.getcwd())
import twin
def trace(x, nbeats=60, dt=0.04):
    """Voltage (1 ms samples) and Ca_i of the last beat for one input row."""
    x = np.ascontiguousarray(x, float); s0 = np.ascontiguousarray(twin.S_M, float)
    n = int(x[twin.IN['BCL']]); out = np.zeros(twin.NOUT); v = np.zeros(n); c = np.zeros(n)
    P = lambda a: a.ctypes.data_as(twin.dp)
    twin.lib.sim_one(P(x), P(s0), nbeats, dt, P(out), None, P(v), P(c), None)
    return out, v, c
