# Builds Supplementary Table 1 (structural uncertainty) from uq.npz (uq_job.py, uq_job2.py): 27 settings x 4 conditions x 32 patients.
import numpy as np, pandas as pd
z = np.load('uq.npz', allow_pickle=True); out, names, conds = z['out'], [str(n) for n in z['names']], z['conds']
APD, EAD, FAIL = 0, 10, 12
ev = lambda o: (o[..., APD] >= 500) | (o[..., EAD] > 0) | (o[..., FAIL] > 0)
rows = []
for s, n in enumerate(names):
    o = out[s]; a = o[..., APD]; E = ev(o).mean(-1)          # conds order: (0,0) (0,1.5) (2.5,0) (2.5,1.5)
    rows.append(dict(setting=n, heat_effect_ms=np.median(a[2] - a[0]), pollution_effect_cool_ms=np.median(a[1] - a[0]),
                     pollution_effect_hot_ms=np.median(a[3] - a[2]), event_cool_clean=E[0], event_cool_polluted=E[1], event_hot_clean=E[2],
                     event_hot_polluted=E[3], S=E[3] - E[1] - E[2] + E[0],
                     ead_or_failure_hot_polluted=int(((o[3][:, EAD] > 0) | (o[3][:, FAIL] > 0)).sum()), apd90_p95_hot_polluted_ms=np.percentile(a[3], 95)))
pd.DataFrame(rows).to_csv('Supplementary_Table_1.csv', index=False)
