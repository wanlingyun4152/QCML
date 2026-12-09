#!/usr/bin/env python3
"""Probe distinct closed-shell RHF solutions at the two flagged H2O geometries."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, null_space, qr
from scipy.optimize import root

from legacy_fci import integrals

HARTREE_TO_EV=27.2114  # from the archived descriptor writer


def stationary(h,g,enuc,nocc,seed):
    size=len(h)
    def fock(p): return h+np.einsum('pqrs,rs->pq',g,p)-.5*np.einsum('prqs,rs->pq',g,p)
    c=seed.copy()
    for it in range(150):
        p=2*c[:,:nocc]@c[:,:nocc].T
        f=fock(p); o=c[:,:nocc]; v=c[:,nocc:]
        z=v.T@f@o
        if np.max(abs(z))<2e-10:break
        rot=np.zeros((size,size)); rot[nocc:,:nocc]=-.13*z;rot[:nocc,nocc:]=.13*z.T
        from scipy.linalg import expm
        c=c@expm(rot)
    o0,v0=c[:,:nocc],c[:,nocc:]

    def basis(x):
        x=x.reshape(size-nocc,nocc); mat=o0+v0@x
        o=np.linalg.qr(mat,mode='reduced')[0]
        v=v0-o0@x.T
        return o,np.linalg.qr(v,mode='reduced')[0]

    def residual(x):
        o,v=basis(x); return (v.T@fock(2*o@o.T)@o).ravel()

    sol=root(residual,np.zeros((size-nocc)*nocc),tol=1e-10)
    o,v=basis(sol.x); p=2*o@o.T; f=fock(p)
    resid=float(np.max(abs(v.T@f@o)))
    if resid>1e-8: return None
    eo=eigh(o.T@f@o,eigvals_only=True); ev=eigh(v.T@f@v,eigvals_only=True)
    return dict(E_RHF_Eh=float(np.sum(p*(h+f))*.5+enuc),HOMO_eV=float(eo[-1]*HARTREE_TO_EV),
                LUMO_eV=float(ev[0]*HARTREE_TO_EV),scf_residual_Eh=resid,aufbau=bool(ev[0]>=eo[-1]-1e-10)),p


def main(out):
    rng=np.random.default_rng(781419)
    result={}
    all_solutions={}
    for r in (2.03,2.01,2.39,2.02,2.40):
        h,g,enuc=integrals('H2O',r); nocc=5
        ref=eigh(h)[1]
        seeds=[ref]
        for n in range(36):
            if n<12:
                seeds.append(qr(ref+rng.normal(scale=.3,size=ref.shape))[0])
            else:
                seeds.append(qr(rng.normal(size=ref.shape))[0])
        for neighbor in (round(r-.01,2),round(r+.01,2)):
            for p in all_solutions.get(neighbor,[]):
                o=eigh(p)[1][:,-nocc:]
                seeds.append(np.column_stack((o,null_space(o.T))))
        d=[]
        all_solutions[r]=[]
        for seed in seeds:
            got=stationary(h,g,enuc,nocc,seed)
            if got is None:continue
            row,p=got
            if not any(abs(row['E_RHF_Eh']-q['E_RHF_Eh'])<1e-8 and abs(row['HOMO_eV']-q['HOMO_eV'])<1e-6 and abs(row['LUMO_eV']-q['LUMO_eV'])<1e-6 for q in d):
                d.append(row)
                all_solutions[r].append(p)
        result[str(r)]=sorted(d,key=lambda q:q['E_RHF_Eh'])
        print(r,len(d),[(q['E_RHF_Eh'],q['HOMO_eV'],q['LUMO_eV'],q['aufbau']) for q in result[str(r)]],flush=True)
    out.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('out',type=Path);main(p.parse_args().out)
