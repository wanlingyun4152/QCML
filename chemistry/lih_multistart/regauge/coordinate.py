"""Exact real UCCSD parameter-coordinate transport, not fitting or optimization.

C_new=C_old@Q; Q does not mix occupied/virtual or spin. Excitation coefficients
are expressed in ascending creation and ascending annihilation pair order.
The uploaded spin-adapted, normalized full UCCSD pool is the coordinate basis.
"""
from itertools import combinations
import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve


def require(x, message):
    if not bool(x):
        raise ValueError(message)


def compound2(q, colex=False):
    q = np.asarray(q, dtype=float)
    require(q.ndim == 2 and q.shape[0] == q.shape[1] and len(q) >= 2,
            'Exterior square requires a square matrix of dimension >=2')
    pairs = list(combinations(range(len(q)), 2))
    if colex:
        pairs.sort(key=lambda pair: sum(1 << p for p in pair))
    pairs = np.asarray(pairs, dtype=int)
    i, j = pairs.T
    return q[i[:, None], i[None, :]] * q[j[:, None], j[None, :]] - \
        q[i[:, None], j[None, :]] * q[j[:, None], i[None, :]]


def rotate_ci(ci, q):
    d = compound2(q, colex=True)
    c = np.asarray(ci, dtype=float).reshape(len(d), len(d))
    return d.T @ c @ d


def validate_rotation(q, nocc=2, symmetry=None, tol=1e-10):
    q = np.asarray(q, dtype=float)
    n = len(q)
    require(q.shape == (n, n) and np.isfinite(q).all(), 'Bad rotation')
    require(np.max(abs(q.T @ q - np.eye(n))) < tol, 'Nonorthogonal rotation')
    require(np.max(abs(q[:nocc, nocc:])) < tol and np.max(abs(q[nocc:, :nocc])) < tol,
            'Rotation mixes occupied and virtual orbitals')
    if symmetry is not None:
        require(len(symmetry) == n, 'Bad symmetry list')
        mismatch = np.asarray(symmetry)[:, None] != np.asarray(symmetry)[None, :]
        require(np.max(abs(q[mismatch]), initial=0.) < tol, 'Rotation mixes irreps')
    return q


def block_polar(m, keys, min_sv=1e-6):
    """Real orthogonal polar match, including reflections; no SO(n) forcing."""
    m = np.asarray(m, dtype=float)
    n = len(keys)
    require(m.shape == (n, n) and np.isfinite(m).all(), 'Bad overlap')
    keys = [tuple(k) for k in keys]
    q = np.zeros_like(m)
    rows = []
    for key in sorted(set(keys)):
        idx = np.array([j for j, k in enumerate(keys) if k == key], dtype=int)
        a = m[np.ix_(idx, idx)]
        l, s, vt = np.linalg.svd(a, full_matrices=False)
        require(float(s[-1]) > min_sv, 'Ill-conditioned chart: %s, min_sv=%g' % (key, s[-1]))
        b = vt.T @ l.T
        q[np.ix_(idx, idx)] = b
        require(np.max(abs(a @ b - (a @ b).T)) < 1e-9, 'Polar symmetry check')
        rows.append({'block': list(key), 'indices': idx.tolist(),
                     'min_sv': float(s[-1]), 'det_Q': float(np.linalg.det(b)),
                     'frobenius_Q_minus_I': float(np.linalg.norm(b - np.eye(len(idx))))})
    validate_rotation(q, sum(k[0] == 'occupied' for k in keys), [k[1] for k in keys])
    return q, rows


class UCCSDTransport:
    def __init__(self, mapping, norb, nocc=2):
        self.norb, self.nocc = int(norb), int(nocc)
        self.no, self.nv = 2 * nocc, 2 * (norb - nocc)
        self.nsing = self.no * self.nv
        self.vpairs = list(combinations(range(self.nv), 2))
        self.opairs = list(combinations(range(self.no), 2))
        vd = {p: j for j, p in enumerate(self.vpairs)}
        od = {p: j for j, p in enumerate(self.opairs)}
        self.size = self.nsing + len(self.vpairs) * len(self.opairs)
        self.nparams = len(mapping)
        row, col, data = [], [], []
        for j, op in enumerate(mapping):
            require(op['parameter_index'] == j and op['layer'] == 0, 'Map order/layer differs')
            require(op['label'][0] in ('single', 'double_sa'), 'Only full UCCSD supported')
            forward_count = 0
            for term in op['terms']:
                word = [tuple(x) for x in term['word']]
                c = float(term['coefficient'])
                cr = [p for p, a in word if a == 1]
                an = [p for p, a in word if a == 0]
                require(len(cr) == len(an) and len(cr) in (1, 2), 'Invalid excitation rank')
                require([a for p, a in word] == [1] * len(cr) + [0] * len(an), 'Not normal ordered')
                forward = all(p >= self.no for p in cr) and all(p < self.no for p in an)
                reverse = all(p < self.no for p in cr) and all(p >= self.no for p in an)
                require(forward or reverse, 'Not occupied-virtual UCCSD; transformation refused')
                require(all(0 <= p < 2 * norb for p, a in word), 'Map out of bounds')
                if not forward:
                    continue
                forward_count += 1
                if len(cr) == 1:
                    r = (cr[0] - self.no) * self.no + an[0]
                else:
                    require(len(set(cr)) == 2 and len(set(an)) == 2, 'Repeated fermion mode')
                    sign = (-1 if cr[0] > cr[1] else 1) * (-1 if an[0] > an[1] else 1)
                    cp = tuple(sorted(p - self.no for p in cr)); ap = tuple(sorted(an))
                    r = self.nsing + vd[cp] * len(self.opairs) + od[ap]
                    c *= sign
                row.append(r); col.append(j); data.append(c)
            require(forward_count > 0, 'Missing forward excitation')
        self.B = sparse.coo_matrix((data, (row, col)), shape=(self.size, self.nparams)).tocsr()
        gram = (self.B.T @ self.B).toarray()
        self.gram = gram
        self.factor = cho_factor(gram, lower=True, check_finite=True)
        self.gram_half_identity_error = float(np.max(abs(gram - .5 * np.eye(self.nparams))))

    def encode(self, theta):
        t = np.asarray(theta, dtype=float)
        require(t.shape == (self.nparams,) and np.isfinite(t).all(), 'Bad parameter vector')
        return np.asarray(self.B @ t)

    def decode(self, coeff):
        c = np.asarray(coeff, dtype=float)
        require(c.shape == (self.size,) and np.isfinite(c).all(), 'Bad excitation coefficients')
        t = cho_solve(self.factor, np.asarray(self.B.T @ c))
        err = float(np.max(abs(self.B @ t - c)))
        require(err < 1e-10, 'Rotated generator leaves original pool; residual=%g' % err)
        return t, err

    def rotate(self, theta, q):
        q = validate_rotation(q, self.nocc)
        require(q.shape == (self.norb, self.norb), 'Rotation dimension mismatch')
        c = self.encode(theta)
        uo = np.kron(q[:self.nocc, :self.nocc], np.eye(2))
        uv = np.kron(q[self.nocc:, self.nocc:], np.eye(2))
        singles = uv.T @ c[:self.nsing].reshape(self.nv, self.no) @ uo
        doubles = compound2(uv).T @ c[self.nsing:].reshape(len(self.vpairs), len(self.opairs)) @ compound2(uo)
        return self.decode(np.concatenate([singles.ravel(), doubles.ravel()]))
