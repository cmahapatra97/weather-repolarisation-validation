import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parent
def check(name,condition):
    assert bool(condition),name
    print('PASS',name)
raw=(root/'ToRORd_dynCl_endo.cellml').read_bytes()
check('original model Git blob',hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()=='657973fc47f12e82354b3bbeb21b73c907233aa3')
meta=json.loads((root/'tor_meta.json').read_text())
check('45 states and 276 algebraic expressions',len(meta['states'])==45 and meta['n_algebraic']==276)
d=pd.read_csv(root/'cross_model_effects.csv').set_index('model')
check('original M reference APD',abs(d.loc['TP06 M (full)','baseline']-404.3)<.05)
check('matched heat sign reversal',d.loc['TP06 M (partial)','heat']<0<d.loc['ToR-dynCl M','heat'])
check('direct heat shortens in all variants',(d.direct_heat<0).all())
u=json.loads((root/'uq_primary60.json').read_text())
check('all 128 primary draws complete',u['n_draws']==u['n_complete']==128)
check('conditional signs',u['fraction_heat_positive']==0 and u['fraction_poll_positive']==1)
check('RERI sign counts',[round(u['reri_'+str(x)]['fraction_positive']*128) for x in [.002,.005,.01,.02]]==[10,7,3,1])
a=pd.read_csv(root/'adaptive_verification.csv')
b=a[(a.method=='BDF')&(a.rtol==1e-8)].set_index('case')
r=a[a.method=='Radau'].set_index('case')
check('adaptive APD agreement',np.max(abs(b.APD90-r.APD90))<=.005+1e-9)
s=pd.read_csv(root/'adaptive_selected.csv')
q=s[(s.method=='fixed_RL_Euler')&(s.sample_dt_ms==.04)].set_index('archive_index')
b=s[s.method=='BDF'].set_index('archive_index')
r=s[s.method=='Radau'].set_index('archive_index')
check('selected adaptive binary agreement',((b.ead==r.ead)&(b.fail==r.fail)).all())
check('three selected threshold flips',int(((q.APD90<500)&(b.APD90>=500)).sum())==3)
g=pd.read_csv(root/'decision_held_joint.csv')
check('no held joint patient targets',(g.n_test==0).all())
p=pd.read_csv(root/'sbc_reduced_summary.csv')
check('two-coordinate surrogate coverage',sorted(p.coverage95.tolist())==[.9375,.9375,.953125,.953125])
print('All reference-output regression assertions passed; not independent validation.')
