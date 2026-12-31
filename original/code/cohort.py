
import numpy as np
SD = dict(sKr=(0.40,0.25,1.8), sKs=(0.30,0.4,1.6), sCaL=(0.15,0.75,1.35), sNaL=(0.40,0.5,3.0), sox=(0.30,0.5,2.0))   # log-normal SD, clip range
def make_cohort(seed, NP):
    """Virtual patients for the 'reality' simulations: susceptibility multipliers from the population prior, plus structural draws
    (temperature coefficients, late-Na and ROS slopes) and individual exposure gains that the twin does not know."""
    rng = np.random.default_rng(seed)
    cl = lambda sig, lo, hi: np.clip(np.exp(rng.normal(0, sig, NP)), lo, hi)
    th = np.stack([cl(*SD['sKr']), cl(*SD['sKs']), cl(*SD['sCaL']), cl(*SD['sNaL']), cl(*SD['sox'])], 1)
    U = lambda lo, hi: rng.uniform(lo, hi, NP)
    struct = dict(qNa=U(1.6,2.6), qCaL=U(1.8,2.8), qto=U(2.0,5.0), qKr=U(2.5,4.0), qKs=U(2.0,4.0), qg=U(1.2,1.6), qpump=U(1.6,2.4), qrel=U(1.6,2.4),
                  kNaL=U(1.5,4.5), kCaL=U(0.2,0.6), kleak=U(1.0,3.0), gNaL0=U(0.005,0.010))
    gT = np.exp(rng.normal(0, 0.25, NP)); gR = np.exp(rng.normal(0, 0.20, NP))
    return th, struct, gT, gR
DAYS_USED = list(range(0, 8)) + list(range(12, 18))      # baseline days 0-7 for personalisation, target days 12-17
HOURS = np.array([2, 8, 14, 20])
T0 = 7.0; NDAYS = 21
def instances(NP):
    idx = (np.array(DAYS_USED)[:, None]*24 + HOURS[None, :]).ravel(); nt = len(idx)
    return np.repeat(np.arange(NP), nt), np.tile(idx, NP)
