"""Mechanical translation of the original C equations to a continuous-time Python RHS.
The Rush-Larsen update is replaced by its defining first-order gate ODE;
the explicit Euler concentration/voltage updates are replaced by derivatives.
No numerical clamps are used in the continuous model.
"""
from pathlib import Path
import re
from pycparser import c_parser,c_ast
root=Path(__file__).resolve().parent
src=(root.parent/'original/code/tp06y.c').read_text(encoding='utf-8')
en=re.search(r'enum \{(.*?)\};',src).group(1).split(',')
consts={x.split('=')[0]:i for i,x in enumerate(en)}
fields=re.search(r'typedef struct \{(.*?)\} Par;',src,re.S).group(0)
derive=src[src.index('static void derive'):src.index('#define GATE')]
step=src[src.index('static inline void step'):src.index('static void analyse')]
step=step.replace('static inline void step(const Par *p, double *s, double dt, double istim)', 'static void step(const Par *p, double *s, double *ds, double istim)')
step=step.replace('GATE(', 'gate(')
step=step[:step.index('  s[CAI]=Cai+dt*dCai;')]+'''  ds[CAI]=dCai; ds[RPR]=dRp;ds[CASR]=dCasr;ds[CASS]=dCass;ds[NAI]=dNai;ds[VM]=dV;ds[KI]=dKi;
}'''
text=fields+'\n'+derive+'\n'+step
text=re.sub(r'//[^\n]*','',text)
ast=c_parser.CParser().parse(text)
def expr(n):
    if isinstance(n,c_ast.Constant):return n.value
    if isinstance(n,c_ast.ID):return 'inp' if n.name=='in' else n.name
    if isinstance(n,c_ast.ArrayRef):return f'{expr(n.name)}[{expr(n.subscript)}]'
    if isinstance(n,c_ast.StructRef):return expr(n.name)+'.'+expr(n.field)
    if isinstance(n,c_ast.BinaryOp):return None
    if isinstance(n,c_ast.UnaryOp):return f'({n.op if n.op!="!" else "not "}{expr(n.expr)})'
    if isinstance(n,c_ast.Cast):return f'int({expr(n.expr)})'
    if isinstance(n,c_ast.TernaryOp):return f'({expr(n.iftrue)} if {expr(n.cond)} else {expr(n.iffalse)})'
    if isinstance(n,c_ast.FuncCall):
        call={'exp':'exp','sqrt':'sqrt','pow':'pow','log':'log','fabs':'fabs'}.get(n.name.name,n.name.name)
        return call+'('+','.join(expr(x) for x in n.args.exprs)+')'
    raise TypeError(type(n))
# separate binary operator expression to avoid nested format string ambiguity
old=expr
def expr(n):
    if isinstance(n,c_ast.BinaryOp):
        op={'&&':'and','||':'or'}.get(n.op,n.op)
        return f'({expr(n.left)} {op} {expr(n.right)})'
    return old(n)
def emit(n,depth=1):
    t='    '*depth
    if isinstance(n,c_ast.Compound):
        return '\n'.join(s for x in n.block_items if (s:=emit(x,depth)))
    if isinstance(n,c_ast.Decl):return t+n.name+' = '+expr(n.init) if n.init else ''
    if isinstance(n,c_ast.Assignment):return t+expr(n.lvalue)+' '+n.op+' '+expr(n.rvalue)
    if isinstance(n,c_ast.If):
        return t+'if '+expr(n.cond)+':\n'+emit(n.iftrue,depth+1)+(('\n'+t+'else:\n'+emit(n.iffalse,depth+1)) if n.iffalse else '')
    if isinstance(n,c_ast.FuncCall) and n.name.name=='gate':
        ix,inf,tau=map(expr,n.args.exprs)
        return t+f'ds[{ix}]=({inf}-s[{ix}])/({tau})'
    raise TypeError(type(n))
defs=[x for x in ast.ext if isinstance(x,c_ast.FuncDef)]
pre='from math import exp,sqrt,pow,log,fabs\nfrom types import SimpleNamespace\nimport numpy as np\n'+''.join(f'{k}={v}\n' for k,v in consts.items())
py=pre+'\ndef derive(inp):\n    p=SimpleNamespace()\n'+emit(defs[0].body)+'\n    return p\n\ndef rhs(t,s,p,istim):\n    ds=np.empty(21)\n'+emit(defs[1].body)+'\n    return ds\n'
(root/'tp06_rhs.py').write_text(py,encoding='utf-8')
