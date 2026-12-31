from pathlib import Path
import pandas as pd,numpy as np
p=Path(__file__).resolve().parent
c=pd.read_csv(p/'cvode_selected_vs_bdf.csv'); assert len(c)==10 and (c.status=='ok').all(); assert np.max(abs(c.APD90_CVODE-c.APD90_BDF))<.0051;assert (c.ead_CVODE==c.ead_BDF).all() and (c.fail_CVODE==c.fail_BDF).all()
s=pd.read_csv(p/'sbc_direct_summary.csv');assert set(s.n)=={32};assert set(s.coverage95)=={30/32,29/32}
r=pd.read_csv(p/'cross_family_inference.csv').iloc[0];assert r.held_joint>0>r.pred_joint_hi95 and abs(r.error+69.4358)<.01
q=pd.read_csv(p/'drug_control_summary.csv');assert len(q)==4 and sorted(q.within_approx_CI.tolist())==[0,0,2,2]
e=pd.read_csv(p/'era5_weather_only_summary.csv');assert len(e)==2 and set(e.hours)=={336};assert set(e.max_T_C)=={46.5,31.2};v=pd.read_csv(p/'era5_weather_only_direct.csv');assert len(v)==14 and (v.failure==0).all();assert abs(np.mean(abs(v.direct_APD_ms-v.emulated_APD_ms))-.8136047)<.0001
print('Phase 3 reference-output checks passed. NOT a claim of independent biological or software validation.')
