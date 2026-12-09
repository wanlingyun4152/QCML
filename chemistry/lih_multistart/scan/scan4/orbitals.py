"""RHF-only, geometry-independent anchor gauge. No VQE/FCI labels enter alignment.

For one allowed block M=C_anchor.T S_cross C_current=L Sigma V.T,
Q=V L.T, so C_aligned=C_current Q and M Q is positive semidefinite.
General rotations within same-symmetry occupied/virtual blocks are allowed:
the resulting orbitals are NOT generally canonical energy eigenvectors.
"""
import itertools
import numpy as np


def block_keys(occupations, symmetries):
    occ=np.asarray(occupations,dtype=float)
    if occ.ndim!=1 or len(symmetries)!=len(occ) or not np.array_equal(occ,np.array([2.,2.]+[0.]*(len(occ)-2))):
        raise ValueError('Expected two doubly occupied orbitals followed by virtuals')
    return [('occupied' if v==2 else 'virtual',str(ir)) for v,ir in zip(occ,symmetries)]


def anchor_rotation(anchor_coeff, current_coeff, cross_overlap, anchor_keys, current_keys, min_singular=1e-6):
    ca=np.asarray(anchor_coeff,dtype=float);ct=np.asarray(current_coeff,dtype=float)
    s=np.asarray(cross_overlap,dtype=float)
    if ca.shape[1]!=ct.shape[1] or s.shape!=(ca.shape[0],ct.shape[0]):
        raise ValueError('Orbital/cross-overlap shapes disagree')
    n=ca.shape[1]
    if len(anchor_keys)!=n or len(current_keys)!=n or not all(np.isfinite(v).all() for v in (ca,ct,s)):
        raise ValueError('Invalid gauge inputs')
    M=ca.T@s@ct;Q=np.zeros((n,n));reports=[]
    keys=sorted(set(anchor_keys))
    if set(keys)!=set(current_keys):
        raise ValueError('Symmetry/occupation blocks differ from anchor')
    for key in keys:
        ia=[i for i,k in enumerate(anchor_keys) if k==key]
        it=[i for i,k in enumerate(current_keys) if k==key]
        if len(ia)!=len(it):
            raise ValueError('Block dimension mismatch '+str(key))
        block=M[np.ix_(ia,it)]
        u,sv,vt=np.linalg.svd(block,full_matrices=False)
        if float(sv[-1])<=min_singular:
            raise ValueError('Ill-conditioned anchor match %s: min singular=%g'%(key,sv[-1]))
        q=vt.T@u.T
        Q[np.ix_(it,ia)]=q
        mq=block@q
        if np.max(np.abs(mq-mq.T))>1e-8 or np.linalg.eigvalsh((mq+mq.T)/2).min() < -1e-8:
            raise RuntimeError('Polar alignment check failed')
        reports.append({'block':list(key),'anchor_columns':ia,'current_columns':it,
                        'singular_values':sv.tolist(),'minimum_singular_value':float(sv[-1])})
    err=float(np.max(np.abs(Q.T@Q-np.eye(n))))
    if err>1e-8:
        raise RuntimeError('Orbital rotation not orthogonal')
    return Q,{'method':'fixed-anchor block polar','blocks':reports,
              'minimum_singular_value':min(r['minimum_singular_value'] for r in reports),
              'rotation_orthogonality_max_error':err,
              'mixes_occupied_with_virtual':False,
              'uses_VQE_or_FCI_labels':False,'generally_noncanonical_orbitals':True}


def rotate_integrals(h, eri, Q):
    h=np.asarray(h);eri=np.asarray(eri);Q=np.asarray(Q)
    n=Q.shape[0]
    if Q.shape!=(n,n) or h.shape!=(n,n) or eri.shape!=(n,n,n,n):
        raise ValueError('Bad integral/rotation dimensions')
    hp=Q.T@h@Q
    gp=np.einsum('pqrs,pi,qj,rk,sl->ijkl',eri,Q,Q,Q,Q,optimize=True)
    if not np.isfinite(hp).all() or not np.isfinite(gp).all():
        raise RuntimeError('Nonfinite rotated integrals')
    return np.ascontiguousarray(hp),np.ascontiguousarray(gp)


def pair_indices(norb):
    return sorted(itertools.combinations(range(norb),2),key=lambda c:sum(1<<i for i in c))


def wedge2(Q):
    """Exterior-square representation in ascending-bit-string determinant order."""
    Q=np.asarray(Q,dtype=float)
    if Q.ndim!=2 or Q.shape[0]!=Q.shape[1]:
        raise ValueError('Square rotation required')
    pairs=np.array(pair_indices(len(Q)),dtype=int)
    i,j=pairs[:,0],pairs[:,1]
    return Q[i[:,None],i[None,:]]*Q[j[:,None],j[None,:]]-Q[i[:,None],j[None,:]]*Q[j[:,None],i[None,:]]


def rotate_ci(ci,Q):
    """Exact coefficient transformation for Nalpha=Nbeta=2, C_new=C_old@Q."""
    D=wedge2(Q);c=np.asarray(ci,dtype=float)
    if c.shape!=(len(D),len(D)):
        raise ValueError('CI shape does not match (2,2) sector')
    return D.T@c@D


def initial_anchor_phases(C):
    """Optional diagnostic only. Actual anchor is stored exactly, not rephased."""
    C=np.array(C,dtype=float,copy=True)
    signs=np.sign(C[np.argmax(abs(C),axis=0),np.arange(C.shape[1])]);signs[signs==0]=1
    return C*signs
