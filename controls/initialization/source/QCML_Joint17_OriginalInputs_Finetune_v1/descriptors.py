"""Original eight numeric descriptors and exact source normalization.

The legacy gate descriptor is intentionally reproduced literally: the old
function is passed a list of JW generators, reads the first term of each,
then repeats the returned sequence ten times and adds HF preparation X gates.
This historical feature is not a count of the complete decomposed UCC circuit.
"""
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import numpy as np
from vendor.qsector.algebra import pool,raw_single,raw_sa_doubles,normalized_anti,_normal_word

ROOT=Path(__file__).resolve().parent
NUMERIC=['bondlengths','no_qubits','no_parameters','no_gates','no_Pauli_strings',
         'no_electron','HOMO (eV)','LUMO (eV)']
SOURCE_SYSTEMS=['BeH2','H2','H2O','H4','HeH+','LiH']
ADDED_SYSTEMS=['N2','H6']
HARTREE_TO_EV=27.2114  # Original scf_from_pyscf.py conversion, not a new constant.
SYMBOLIC_ZERO=1e-12
FINAL_COMPRESSION=1e-15
_popcount=int.bit_count if hasattr(int,'bit_count') else lambda n:bin(n).count('1')


def source_schema():
    schema=json.loads((ROOT/'source_schema.json').read_text())
    expected=json.loads((ROOT/'source17.json').read_text())['seeds'][0]['inference_schema_sha256']
    if hashlib.sha256((ROOT/'source_schema.json').read_bytes()).hexdigest()!=expected:
        raise ValueError('Source inference schema checksum changed')
    if schema['numeric_features']!=NUMERIC or schema['systems']!=SOURCE_SYSTEMS:
        raise ValueError('Original descriptor order changed')
    return schema


def encode(numeric,system,expanded=False):
    """Never fit a new scaler. The first fourteen entries retain source semantics."""
    spec=source_schema();a=np.asarray(numeric,dtype=np.float64)
    if a.ndim!=2 or a.shape[1]!=8 or not np.isfinite(a).all():raise ValueError('Expected finite [N,8] original numeric descriptors')
    names=SOURCE_SYSTEMS+(ADDED_SYSTEMS if expanded else [])
    if system not in names:raise ValueError('Unknown system: '+system)
    z=(a-np.asarray(spec['scaler']['mean']))/np.asarray(spec['scaler']['scale'])
    onehot=np.zeros((len(a),len(names)),dtype=np.float64);onehot[:,names.index(system)]=1
    return np.concatenate([z,onehot],axis=1).astype(np.float32)


def feature_names(expanded=False):
    return NUMERIC+['system_'+s for s in SOURCE_SYSTEMS+(ADDED_SYSTEMS if expanded else [])]


def pauli_product(a,b):
    x,z=a;y,w=b;out=(x^y,z^w)
    phase=(1j)**(_popcount(x&z)+_popcount(y&w)-_popcount(out[0]&out[1]))
    return out,phase*(-1 if _popcount(z&y)%2 else 1)


@lru_cache(maxsize=200000)
def jordan_wigner_word(word):
    out={(0,0):1.}
    for index,creation in word:
        new={};x=1<<index;z=x-1
        for p,v in out.items():
            for q,c in [((x,z),.5),((x,z|x),-.5j if creation else .5j)]:
                key,phase=pauli_product(p,q);new[key]=new.get(key,0)+v*c*phase
        out=new
    return tuple(out.items())


def jordan_wigner(fermion):
    out={}
    for word,c in fermion.items():
        for p,v in jordan_wigner_word(word):out[p]=out.get(p,0)+c*v
    return {p:v for p,v in out.items() if abs(v)>SYMBOLIC_ZERO}


def descriptor_pool(norb,nocc,family):
    if family!='uccgsd' or norb<=6:return pool(norb,nocc,family)
    # Larger generalized pools are used here for descriptor calibration, not VQE.
    out=[];labels=[]
    def add(raw,label):
        q=normalized_anti(raw)
        if q is not None:out.append(q);labels.append(label)
    for p in range(norb):
        for q in range(p,norb):add(raw_single(p,q),['single',p,q])
    pairs=[(p,q) for p in range(norb) for q in range(p,norb)]
    for pos,(p,q) in enumerate(pairs):
        for r,s in pairs[pos:]:
            for spin,raw in enumerate(raw_sa_doubles(p,q,r,s)):add(raw,['double_sa',p,q,r,s,spin])
    return out,labels


@lru_cache(maxsize=100)
def legacy_gate_count(norb,nocc,family,layers=1):
    ops,_=descriptor_pool(norb,nocc,family);cost=0
    for op in ops:
        terms=jordan_wigner(op.terms)
        if not terms:raise ValueError('Empty JW generator')
        x,z=next(iter(terms))
        if x|z:cost+=2*_popcount(x)+2*(_popcount(x|z)-1)+1
    return int(10*layers*cost+2*nocc)


def hamiltonian_paulis(h1,eri,constant,symbolic_zero=SYMBOLIC_ZERO):
    """Symbolic JW only; never allocate a 2**n_qubits state or matrix.

    Same interleaved spin labels and h2[p,s,q,r]/2 convention as the original
    scf_from_pyscf.hamiltonian; symbolic cancellation then compress(1e-15).
    """
    h1=np.asarray(h1,dtype=np.float64);eri=np.asarray(eri,dtype=np.float64);n=len(h1)
    if h1.shape!=(n,n) or eri.shape!=(n,n,n,n) or not np.isfinite(h1).all() or not np.isfinite(eri).all():
        raise ValueError('Invalid integral arrays')
    fermion={():float(constant)}
    def add(word,value):
        if abs(value)<=symbolic_zero:return
        for term,sign in _normal_word(word):
            a=fermion.get(term,0)+value*sign
            if abs(a)<=symbolic_zero:fermion.pop(term,None)
            else:fermion[term]=a
    for p in range(n):
        for q in range(n):
            for spin in [0,1]:add(((2*p+spin,1),(2*q+spin,0)),float(h1[p,q]))
    for p in range(n):
        for q in range(n):
            for r in range(n):
                for s in range(n):
                    value=float(eri[p,s,q,r])*.5
                    if abs(value)<=symbolic_zero:continue
                    for a,b in [(0,0),(0,1),(1,0),(1,1)]:
                        add(((2*p+a,1),(2*q+b,1),(2*r+b,0),(2*s+a,0)),value)
    out={}
    for word,c in fermion.items():
        for term,value in jordan_wigner_word(word):
            a=out.get(term,0)+c*value
            if abs(a)<=symbolic_zero:out.pop(term,None)
            else:out[term]=a
    return {p:v for p,v in out.items() if abs(v)>FINAL_COMPRESSION}


def numeric_row(R,norb,nelec,nparams,npauli,homo_Eh,lumo_Eh,family='uccsd',layers=1):
    return [float(R),2*norb,int(nparams),legacy_gate_count(norb,nelec//2,family,layers),
            int(npauli),int(nelec),round(float(homo_Eh)*HARTREE_TO_EV,10),
            round(float(lumo_Eh)*HARTREE_TO_EV,10)]
