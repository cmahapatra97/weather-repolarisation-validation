
import numpy as np
# ---------------- stylised environmental scenarios (NOT observations) ----------------
def ar1(rng, n, phi, sd):
    x = np.zeros(n); e = rng.normal(0, sd*np.sqrt(1-phi**2), n); x[0] = rng.normal(0, sd)
    for i in range(1, n): x[i] = phi*x[i-1] + e[i]
    return x
def scenario(kind, days=14, seed=0, t0=0.0):
    """Hourly forcing (T degC, RH %, ws m/s, PM2.5 ug/m3, O3 ug/m3) for a stylised episode.
    kind='heat_smoke': heat dome plus a concurrent smoke/dust pollution episode (pre-monsoon, NW-India-like).
    kind='cold_smog' : cool, stagnant, high-PM2.5 winter episode."""
    rng = np.random.default_rng(seed); n = days*24; t = np.arange(n); h = t % 24; d = t/24.0 - t0
    if kind == 'heat_smoke':
        Tm = 32 + 6.0*np.exp(-0.5*((d-8.0)/3.0)**2); A = 6.0
        T = Tm + A*np.sin(2*np.pi*(h-9)/24) + ar1(rng, n, 0.93, 0.9)
        RH = np.clip(48 - 1.7*(T-30) + ar1(rng, n, 0.95, 6), 8, 95); ws = np.clip(1.8 + ar1(rng, n, 0.9, 0.6), 0.3, 5)
        pm_base = 65 + 140*np.exp(-0.5*((d-7.0)/2.5)**2)
        o3 = np.clip(35 + 5.2*np.clip(T-26, 0, None)*np.clip(np.sin(2*np.pi*(h-6)/24), 0, None) + ar1(rng, n, 0.9, 6), 5, None)
    elif kind == 'cold_smog':
        Tm = 11 - 3*np.exp(-0.5*((d-6.0)/3.0)**2); A = 4.5
        T = Tm + A*np.sin(2*np.pi*(h-9)/24) + ar1(rng, n, 0.93, 0.8)
        RH = np.clip(78 - 0.8*(T-10) + ar1(rng, n, 0.95, 6), 25, 99); ws = np.clip(0.9 + ar1(rng, n, 0.9, 0.4), 0.2, 3)
        pm_base = 90 + 300*np.exp(-0.5*((d-6.5)/2.8)**2)
        o3 = np.clip(18 + 2.0*np.clip(T-8, 0, None)*np.clip(np.sin(2*np.pi*(h-6)/24), 0, None) + ar1(rng, n, 0.9, 3), 3, None)
    else: raise ValueError(kind)
    diur = 1 + 0.35*np.cos(2*np.pi*(h-4)/24)          # night/early-morning maximum (shallow boundary layer)
    PM = np.clip(pm_base*diur*np.exp(ar1(rng, n, 0.96, 0.18)), 5, None)
    return dict(T=T, RH=RH, ws=ws, PM=PM, O3=o3)
def apparent_T(T, RH, ws):                    # Steadman (1984), non-radiative form
    e = RH/100.0*6.105*np.exp(17.27*T/(237.7+T)); return T + 0.33*e - 0.70*ws - 4.00
def exposure(env, tau_h=3.0, pm_gain=0.0035, o3_gain=0.004, heat_ros=0.15, g_core=0.10, g_cold=0.03):
    """Maps ambient forcing to cell-level drivers: core-temperature offset dT (degC) and oxidative-stress index ROS."""
    AT = apparent_T(env['T'], env['RH'], env['ws'])
    target = g_core*np.clip(AT-33.0, 0, None) - g_cold*np.clip(12.0-env['T'], 0, None)
    a = 1-np.exp(-1.0/tau_h); dT = np.zeros_like(target); x = 0.0
    for i, v in enumerate(target): x += a*(v-x); dT[i] = x
    ros = pm_gain*env['PM'] + o3_gain*env['O3'] + heat_ros*np.clip(dT, 0, None)
    return dT, ros, AT
