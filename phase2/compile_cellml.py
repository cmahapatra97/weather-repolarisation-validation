"""Restricted CellML 1.0/MathML compiler for the exact audited ToRORd-dynCl file.
No equation is inferred or transcribed manually; unsupported tags/units fail closed.
Source: jtmff/torord, cellml/ToRORd_dynCl_endo.cellml, GPL-3.0, Git blob 657973fc47f12e82354b3bbeb21b73c907233aa3.
"""
from pathlib import Path
import xml.etree.ElementTree as E
import re,json,numpy as np,hashlib
root=Path(__file__).resolve().parent
file=root/'ToRORd_dynCl_endo.cellml';b=file.read_bytes()
assert hashlib.sha1(b'blob '+str(len(b)).encode()+bytes([0])+b).hexdigest()=='657973fc47f12e82354b3bbeb21b73c907233aa3'
doc=E.fromstring(b); tag=lambda n:n.tag.split('}')[-1]
comps={x.attrib['name']:x for x in doc if tag(x)=='component'}
vars={(c,v.attrib['name']):v.attrib for c,e in comps.items() for v in e if tag(v)=='variable'}
parent={k:k for k in vars}
def find(k):
    if parent[k]!=k:parent[k]=find(parent[k])
    return parent[k]
def union(a,b):
    assert vars[a]['units']==vars[b]['units'],(a,b,vars[a]['units'],vars[b]['units'])
    parent[find(b)]=find(a)
for conn in [x for x in doc if tag(x)=='connection']:
    m=next(x for x in conn if tag(x)=='map_components')
    for v in [x for x in conn if tag(x)=='map_variables']:
        union((m.attrib['component_1'],v.attrib['variable_1']),(m.attrib['component_2'],v.attrib['variable_2']))
def ident(c,v):return 'v_'+ '_'.join(find((c,v)))
def cname(n,c):return ident(c,n.text.strip())
def expr(n,c):
    typ=tag(n)
    if typ=='ci':
        a=cname(n,c);return a,{a}
    if typ=='cn':
        if n.attrib.get('type')=='e-notation':s=n.text.strip()+'e'+list(n)[0].tail.strip()
        else:s=n.text.strip()
        return repr(float(s)),set()
    if typ=='piecewise':
        other=None;parts=[];deps=set()
        for k in n:
            children=list(k); ex,d=expr(children[0],c);deps|=d
            if tag(k)=='otherwise':other=ex
            else:
                assert tag(k)=='piece';co,d=expr(children[1],c);deps|=d;parts.append((ex,co))
        assert other is not None
        for ex,co in reversed(parts):other=f'({ex} if {co} else {other})'
        return other,deps
    if typ!='apply':raise ValueError(typ)
    q=list(n);op=tag(q[0]);args=[expr(k,c) for k in q[1:]]
    v=[x[0] for x in args];deps=set().union(*(x[1] for x in args))
    ops={'times':'*','plus':'+','divide':'/','power':'**','lt':'<','leq':'<=','geq':'>=','eq':'==','and':' and '}
    if op in ops:s='('+ops[op].join(v)+')'
    elif op=='minus':s='(-'+v[0]+')' if len(v)==1 else '('+'-'.join(v)+')'
    elif op in ('exp','ln','root','floor'):
        assert len(v)==1,(op,v);s={'ln':'log','root':'sqrt'}.get(op,op)+'('+v[0]+')'
    else:raise ValueError((op,v))
    return s,deps
init={};algebra={};ode={};source={}
for (c,k),v in vars.items():
    if 'initial_value' in v:
        name=ident(c,k);value=float(v['initial_value'])
        if name in init:assert init[name]==value
        init[name]=value
for c,comp in comps.items():
    for math in [x for x in comp if tag(x)=='math']:
        for eq in math:
            op,lhs,rhs=list(eq); assert tag(op)=='eq'
            der=tag(lhs)=='apply'
            if der:
                dd=list(lhs);assert tag(dd[0])=='diff';assert tag(dd[1])=='bvar';name=cname(dd[2],c)
            else:name=cname(lhs,c)
            target=ode if der else algebra;assert name not in target,(name,c)
            target[name]=expr(rhs,c);source[name]=c
states=list(ode);assert all(k in init for k in states)
constants={k:v for k,v in init.items() if k not in ode}
state0=np.array([init[k] for k in states])
p_names=['tempK','celltype','bcl','gKr','gNaL','gCaL','qg','qNa','qCaL','qto','qKr','qKs','stim']
# All default multipliers one, temperature 310 K. Stimulus is explicitly controlled to avoid discontinuity issues.
override={ident('physical_constants','T'):'p[0]',ident('environment','celltype'):'p[1]',ident('membrane','i_Stim_Period'):'p[2]'}
for c,k,vs in [('IKr','GKr_b','p[3]*p[6]'),('INaL','GNaL_b','p[4]*p[6]'),('ICaL','PCa_b','p[5]*p[6]'),('INa','GNa','p[6]'),('Ito','Gto_b','p[6]'),('IKs','GKs_b','p[6]'),('IK1','GK1_b','p[6]')]:
    k0=ident(c,k);override[k0]=repr(constants[k0])+'*'+vs
timeid=ident('environment','time')
# use explicit current for stimulus algebra, whose equation includes periodic discontinuities.
stimvar=ident('membrane','Istim') if ('membrane','Istim') in vars else ident('membrane','i_Stim')
assert stimvar in algebra
algebra[stimvar]=('p[12]',set())
code=['from math import exp,log,sqrt,floor','import numpy as np','', 'def rhs(t,y,p):']
for i,s in enumerate(states):code.append(f'    {s}=y[{i}]')
for k,v in constants.items():code.append('    '+k+'='+override.get(k,repr(v)))
code.append('    '+timeid+'=t')
done=set(states)|set(constants)|{timeid};pending=algebra.copy()
while pending:
    changed=False
    for k,(e,d) in list(pending.items()):
        if d<=done:
            code.append(f'    {k}={e}');done.add(k);del pending[k];changed=True
    if not changed:raise ValueError({k:sorted(d-done) for k,(e,d) in pending.items()})
q={'INa':7,'INaL':7,'ICaL':8,'Ito':9,'IKr':10,'IKs':11}
code.append('    dy=np.empty('+str(len(states))+')')
for i,k in enumerate(states):
    e,d=ode[k];assert d<=done
    scale=f'*p[{q[source[k]]}]' if source[k] in q else ''
    code.append(f'    dy[{i}]=({e}){scale}')
code.append('    return dy')
(root/'tor_rhs.py').write_text('\n'.join(code)+'\n',encoding='utf-8')
names={f'{a}.{b}':ident(a,b) for a,b in vars}
vname=ident('membrane','v'); vi=states.index(vname)
np.save(root/'tor_state_initial.npy',state0)
(root/'tor_meta.json').write_text(json.dumps({'states':states,'voltage_index':vi,'params':p_names,'n_algebraic':len(algebra),'n_connections':sum(tag(x)=='connection' for x in doc),'source_blob':'657973fc47f12e82354b3bbeb21b73c907233aa3'},indent=2))
print('generated',len(states),'states',len(algebra),'algebraic expressions', 'V index',vi,'stimulus',stimvar)
