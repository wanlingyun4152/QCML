"""Independent sector Hamiltonian; contracted s Gaussian integrals for H chains."""
from itertools import combinations

import numpy as np
from scipy.linalg import eigh
from scipy.sparse import coo_matrix
from scipy.special import erf

BOHR_ANGSTROM = 0.52917721092
STO3G_H = ((3.42525091, 0.62391373, 0.16885540), (0.15432897, 0.53532814, 0.44463454))


def s_integrals(z, charges, shells):
    """All orbitals are contracted s shells; one shell on each center here."""
    z, charges = np.asarray(z), np.asarray(charges)
    exps, coeffs = (np.asarray(a).ravel() for a in zip(*shells))
    if len(z) != len(charges) or len(exps) != 3 * len(z):
        raise ValueError('Unexpected basis layout')
    x = np.repeat(z, 3)
    a, b = exps[:, None], exps[None, :]
    p = a + b
    center = (a*x[:, None] + b*x[None, :])/p
    mu_r2 = a*b/p*(x[:, None]-x[None, :])**2
    k = np.exp(-mu_r2)

    def boys0(t):
        result = np.ones_like(t)
        positive = t > 1e-14
        u = np.sqrt(t[positive])
        result[positive] = np.sqrt(np.pi)*erf(u)/(2*u)
        return result

    s = (np.pi/p)**1.5*k
    t = (a*b/p)*(3-2*mu_r2)*s
    v = (-2*np.pi*k/p) * (boys0(p[..., None]*(center[..., None]-z)**2) @ charges)
    p1,p2 = p[:, :, None, None], p[None, None, :, :]
    delta = center[:, :, None, None]-center[None, None, :, :]
    g = (2*np.pi**2.5)/(p1*p2*np.sqrt(p1+p2)) * k[:, :, None, None]*k[None, None, :, :]
    g *= boys0(p1*p2/(p1+p2)*delta**2)

    c = np.zeros((len(x), len(z)))
    c[np.arange(len(x)),np.repeat(np.arange(len(z)),3)] = coeffs*(2*exps/np.pi)**0.75
    c /= np.sqrt(np.diag(c.T@s@c))
    eig, u = eigh(c.T@s@c)
    if eig[0] < 1e-9:
        raise ValueError('AO overlap is singular')
    c = c @ ((u/eig**0.5) @ u.T)
    np.testing.assert_allclose(c.T@s@c,np.eye(len(z)),atol=2e-12,rtol=0)
    enuc = sum(charges[i]*charges[j]/abs(z[i]-z[j]) for i,j in combinations(range(len(z)),2))
    return c.T@(t+v)@c, np.einsum('ip,jq,kr,ls,ijkl->pqrs',c,c,c,c,g,optimize=True), enuc


class SectorHamiltonian:
    """Spin-summed excitation operators in alpha-major determinant ordering."""

    def __init__(self, norb, na, nb):
        def strings(n):
            return sorted(sum(1<<i for i in c) for c in combinations(range(norb),n))
        a,b = strings(na),strings(nb)
        self.norb = norb
        self.dim = len(a)*len(b)
        combined = [x|(y<<norb) for x in a for y in b]
        lookup = {bits:i for i,bits in enumerate(combined)}
        rows,cols,vals = [],[],[]
        for pq in range(norb*norb):
            p,q = divmod(pq,norb)
            for shift in (0,norb):
                pm,qm = 1<<(p+shift),1<<(q+shift)
                for j,bits in enumerate(combined):
                    if not bits&qm:
                        continue
                    midway = bits^qm
                    if midway&pm:
                        continue
                    i = lookup[midway|pm]
                    exponent = (bits&(qm-1)).bit_count()+(midway&(pm-1)).bit_count()
                    rows.append(pq*self.dim+i)
                    cols.append(j)
                    vals.append(1-2*(exponent%2))
        self.ops = coo_matrix((np.asarray(vals,float),(rows,cols)),shape=(norb*norb*self.dim,self.dim)).tocsr()
        self.transpose = self.ops.T.tocsr()

    def action(self, h, g, constant):
        n,d = self.norb,self.dim
        if h.shape!=(n,n) or g.shape!=(n,n,n,n):
            raise ValueError('Integral shape mismatch')
        # E_pq E_rs includes delta(q,r) E_ps; subtract that one-body term.
        one = (h-0.5*np.einsum('pqqs->ps',g)).reshape(-1)
        two = 0.5*g.reshape(n*n,n*n)

        def mv(c):
            c = np.asarray(c).reshape(d)
            ec = (self.ops@c).reshape(n*n,d)
            inner = (two@ec).reshape(n,n,d).transpose(1,0,2).reshape(-1)
            return one@ec + self.transpose@inner + constant*c
        return mv

    def lowest_dense(self,h,g,constant):
        mv = self.action(h,g,constant)
        matrix = np.column_stack([mv(c) for c in np.eye(self.dim)])
        np.testing.assert_allclose(matrix,matrix.T,atol=1e-11,rtol=0)
        eigenvalues,vecs = eigh(matrix,subset_by_index=[0,0])
        return float(eigenvalues[0]),float(np.linalg.norm(matrix@vecs[:,0]-eigenvalues[0]*vecs[:,0]))
