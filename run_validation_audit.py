"""Validation reanalysis: archived direct-run effects and clearly labelled interpolation."""
from run_revision import ROOT,OUT
import numpy as np, csv, json
raw=np.load(ROOT/"original"/"validation"/"validation_stage2_raw.npz")
stage=np.load(ROOT/"original"/"validation"/"validation_stage1_raw.npz")
def effect(x):
    return float(np.mean(x)),float(np.std(x,ddof=1)/np.sqrt(len(x)))
rows=[]
for name in ("nominal","nominal_noHR","f3_0.1","dKo_-2.0"):
    key=lambda a,b:raw[f"B_{name}_{a}_{b}"]
    base,h,p,hp=key(0,0),key(1,.15),key(0,.2),key(1,.35)
    ok=np.all(np.stack([(o[:,12]==0)&(o[:,10]==0)&np.isfinite(o[:,0]) for o in (base,h,p,hp)]),axis=0)
    a=h[ok,0]-base[ok,0];b=p[ok,0]-base[ok,0];d=hp[ok,0]-h[ok,0]-p[ok,0]+base[ok,0]
    scale=.035/.2
    aa,ase=effect(a);bb,bse=effect(b);dd,dse=effect(d)
    # approximate small pollution perturbation by interpolation; not real new cell runs.
    bp=bb*scale;dp=dd*scale
    beta=np.log(1.02)/bp if bp>0 else np.nan
    rheat=np.exp(beta*aa);rjoint=np.exp(beta*(aa+bp+dp))
    rows.append(dict(setting=name,n_complete=int(ok.sum()),heat_ms=aa,heat_mcse_ms=ase,pollution_0_2_ms=bb,
          pm10_interpolated_ms=bp,pm10_mcse_ms=bse*scale,interaction_interpolated_ms=dp,interaction_mcse_ms=dse*scale,
          beta_pollution_matched_per_ms=beta,implied_heat_rr=rheat,implied_interaction_reri=rjoint-rheat-1.02+1))
with (OUT/"exposure_scale_audit.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
comp=[]
for r in (0.5,1.0,1.5,2.0):
    for block in (1.0,.49,.05):
        a=stage[f"A1_{r}_{block}"];base=stage[f"A1_0.0_{block}"]
        mean,se=effect(a[:,0]-base[:,0])
        comp.append(dict(ros=r,remaining_late_INa=block,paired_APD_change_ms=mean,MCSE_ms=se,ead_n=int((a[:,10]>0).sum()),n=len(a)))
with (OUT/"component_C1.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(comp[0]));w.writeheader();w.writerows(comp)
print(json.dumps(rows,indent=2))
