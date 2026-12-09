"""Independent small full-Fock/Jordan-Wigner checks and source-algebra comparison.
Never builds a full-Fock state for norb>6. Historical orbitals/labels NOT imported.
"""
from pathlib import Path
from functools import lru_cache
import ast
import hashlib
import json
import numpy as np
from scipy import sparse
from .algebra import Fermion,normal_ordered,dagger,pool
from .sector import Sector,CompiledPool
from .ansatz import Ansatz,evolve

@lru_cache(maxsize=24)
def _ladder(nqubit,q,action):
    if not 0<=q<nqubit<=12:raise ValueError('Full-Fock checks limited to <=12 spin orbitals')
    I=sparse.eye(2,format='csr');Z=sparse.diags([1.,-1.],format='csr')
    small=sparse.csr_matrix([[0.,0.],[1.,0.]]) if action else sparse.csr_matrix([[0.,1.],[0.,0.]])
    A=sparse.csr_matrix([[1.]])
    for k in range(nqubit):A=sparse.kron(A,Z if k<q else small if k==q else I,format='csr')
    return A

def jw_matrix(poly,nqubits):
    if nqubits>12:raise ValueError('Full-Fock guard')
    D=1<<nqubits;out=sparse.csr_matrix((D,D),dtype=complex)
    for term,c in poly.terms.items():
        A=sparse.eye(D,format='csr')
        for q,a in term:A=A@_ladder(nqubits,q,a)
        out+=c*A
    if out.nnz and abs(out.data.imag).max()>1e-14:raise ValueError('Unexpected complex generator')
    out=out.real.tocsr();out.eliminate_zeros();return out

def legacy_pool(m,nocc,family):
    """Execute only class definitions from the two hash-locked user snapshots.
    Symbolic Fermion API is local; this is not an OpenFermion/legacy-workflow rerun.
    Matrix convention is separately checked against explicit Kronecker JW.
    """
    root=Path(__file__).resolve().parents[1]
    lock=json.loads((root/'legacy_algebra/manifest.json').read_text())
    ns={'np':np,'FermionOperator':Fermion,'hermitian_conjugated':dagger,'normal_ordered':normal_ordered}
    import contextlib,io
    for name,classname in [('operators.py.txt','Operators'),('fermion_operator.py.txt','FermionOps')]:
        raw=(root/'legacy_algebra'/name).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=lock[name]['sha256']:raise RuntimeError('Legacy algebra snapshot modified')
        tree=ast.parse(raw)
        nodes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==classname]
        if len(nodes)!=1:raise RuntimeError('Legacy class not found')
        exec(compile(ast.Module(body=nodes,type_ignores=[]),name,'exec'),ns)
    obj=object.__new__(ns['FermionOps'])
    obj._norb=m;obj._noa=obj._nob=nocc;obj._nva=obj._nvb=m-nocc
    obj._isym='SA';obj._complex=False;obj._one_body=True;obj._low_memory=True;obj._kproduct=1;obj._ops=[]
    obj._sym_reduce=False;obj._pbc=False
    with contextlib.redirect_stdout(io.StringIO()):
        getattr(obj,{'uccsd':'sd_ops_pools','uccgsd':'gsd_ops_pools','kupccgsd':'pgsd_ops_pools'}[family])()
    return obj._ops

def original_hamiltonian(h1,eri,enuc):
    m=len(h1);H=Fermion((),enuc)
    # Literal spin/orbital contraction used in uploaded scf_from_pyscf.hamiltonian.
    for p in range(m):
        for q in range(m):
            for spin in (0,1):H+=Fermion(((2*p+spin,1),(2*q+spin,0)),float(h1[p,q]))
            for r in range(m):
                for s in range(m):
                    val=.5*float(eri[p,s,q,r])
                    if val == 0:continue
                    for a in (0,1):
                        for b in (0,1):H+=Fermion(((2*p+a,1),(2*q+b,1),(2*r+b,0),(2*s+a,0)),val)
    return H

def maxabs(A):return float(abs(A.data).max(initial=0.))

def algebra_equivalence(m=6,nocc=2):
    s=Sector(m,nocc,nocc);idx,sign=s.full_embedding();reports=[]
    for family in ('uccsd','uccgsd','kupccgsd'):
        new,labels=pool(m,nocc,family);old=legacy_pool(m,nocc,family)
        if len(new)!=len(old):raise AssertionError('Pool length mismatch')
        symbolic_error=0.;matrix_error=0.
        for a,b in zip(new,old):
            keys=set(a.terms)|set(b.terms)
            symbolic_error=max(symbolic_error,max((abs(a.terms.get(k,0)-b.terms.get(k,0)) for k in keys),default=0))
            M=jw_matrix(b,2*m)[idx,:][:,idx].multiply(sign[:,None]*sign[None,:]).tocsr()
            matrix_error=max(matrix_error,maxabs(s.matrix(a)-M))
        if symbolic_error>1e-13 or matrix_error>1e-12:raise AssertionError('Legacy/JW comparison failed')
        reports.append({'family':family,'n_spatial':m,'base_generators':len(new),'symbolic_max_error':float(symbolic_error),'projected_JW_max_error':matrix_error})
    return reports

class MatrixHamiltonian:
    def __init__(self,A):self.A=A
    def apply(self,v):return self.A@v

def check_states_and_gradient(ham,s,family,layers,seed=123):
    ops,labels=pool(s.norb,s.nalpha,family);c=CompiledPool(s,ops);a=Ansatz(c,ham,layers)
    rng=np.random.default_rng(seed);theta=rng.normal(0,.025,size=a.nparams)
    e,g=a.value_grad(theta);psi=a.state(theta)
    # Old expression: same normalized operators; one exp(sum) per layer, in order.
    ind,sgn=s.full_embedding();full=np.zeros(1<<(2*s.norb));full[ind]=sgn*s.hf()
    for layer in theta.reshape(layers,-1):
        poly=sum((op*t for op,t in zip(ops,layer)),Fermion())
        full=evolve(jw_matrix(poly,2*s.norb),full)
    folded=sgn*full[ind];leak=float(np.linalg.norm(full)**2-np.linalg.norm(folded)**2)
    state_err=float(abs(folded-psi).max());efull=float(folded@ham.apply(folded)/(folded@folded))
    errors=[]
    # Deterministically spaced indices + random normalized directional derivative.
    for j in sorted(set(np.linspace(0,a.nparams-1,min(6,a.nparams),dtype=int).tolist())):
        h=2e-5;t=theta.copy();t[j]+=h;v1=a.energy(t);t[j]-=2*h;v0=a.energy(t)
        fd=(v1-v0)/(2*h);errors.append(abs(fd-g[j]))
    direction=rng.normal(size=a.nparams);direction/=np.linalg.norm(direction);h=2e-5
    fd=(a.energy(theta+h*direction)-a.energy(theta-h*direction))/(2*h)
    errors.append(abs(fd-float(g@direction)))
    checks={'state':state_err<1e-10,'energy':abs(e-efull)<1e-10,'leakage':abs(leak)<1e-10,'gradient':max(errors)<5e-7,'norm':abs(psi@psi-1)<1e-9}
    checks={k:bool(v) for k,v in checks.items()}
    row={'family':family,'layers':layers,'parameters':a.nparams,'state_max_difference':state_err,'energy_abs_difference_Eh':abs(e-efull),'sector_leakage_squared':leak,'gradient_fd_max_abs_difference':max(errors),'checks':checks,'quadrature':a.last_quadrature}
    if not all(checks.values()):raise AssertionError(json.dumps(row))
    return row
