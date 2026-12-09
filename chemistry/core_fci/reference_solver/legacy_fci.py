"""Independent all-electron STO-3G FCI for the six archived geometry scans."""
from concurrent.futures import ProcessPoolExecutor
import csv
import ctypes as ct
from itertools import combinations
import sys
from pathlib import Path
from zipfile import ZipFile
import io

import numpy as np
from scipy.linalg import eigh
from scipy.sparse.linalg import LinearOperator, eigsh
from replay_reference import BOHR_ANGSTROM, STO3G_H, SectorHamiltonian, s_integrals


LIB = ct.CDLL(str(Path(__file__).resolve().with_name('sto3g_integrals.so')))
CP = ct.POINTER(ct.c_double)
IP = ct.POINTER(ct.c_int)
LIB.ints.argtypes = [ct.c_int,ct.c_int,IP,IP,CP,CP,CP,CP,CP,CP,CP]
LIB.ints.restype = None
Z = {'H':1,'He':2,'Li':3,'Be':4,'O':8}
CORE = {'H':STO3G_H[0], 'He':(6.36242139,1.15892300,.31364979), 'Li':(16.1195750,2.9362007,.7946505),
        'Be':(30.1678710,5.4951153,1.4871927), 'O':(130.7093200,23.8088610,6.4436083)}
SP = {'Li':(.6362897,.1478601,.0480887), 'Be':(1.3148331,.3055389,.0993707), 'O':(5.0331513,1.1695961,.3803890)}
SC = (-.09996723,.39951283,.70011547)
PC = (.15591627,.60768372,.39195739)
SECTORS = {}


def geometry(mol,R):
    if mol in ('H2','HeH+','LiH'):
        return {'H2':('H','H'),'HeH+':('He','H'),'LiH':('Li','H')}[mol],[(0,0,0),(0,0,R)]
    if mol=='H4':
        return ('H',)*4,[(0,0,j*R) for j in range(4)]
    if mol=='BeH2':
        return ('Be','H','H'),[(0,0,0),(0,0,-R),(0,0,R)]
    if mol=='H2O':
        a=np.deg2rad(104.5/2); x,z=R*np.sin(a),R*np.cos(a)
        return ('O','H','H'),[(0,0,0),(x,0,z),(-x,0,z)]
    raise ValueError(mol)


def integrals(mol,R):
    symbols, pos=geometry(mol,R)
    coords=np.array(pos,dtype=float)/BOHR_ANGSTROM
    charges=np.asarray([Z[s] for s in symbols],dtype=float)
    data=[]
    for i,s in enumerate(symbols):
        data.append((-1,i,CORE[s],STO3G_H[1]))
        if s in SP:
            data.append((-1,i,SP[s],SC))
            data.extend((j,i,SP[s],PC) for j in range(3))
    axes,atom,ex,co=zip(*data)
    axes,atom=np.array(axes,np.int32),np.array(atom,np.int32)
    ex,co=np.array(ex,float),np.array(co,float)
    n=len(axes)
    s,h,g=np.zeros((n,n)),np.zeros((n,n)),np.zeros((n,n,n,n))
    LIB.ints(n,len(charges),axes.ctypes.data_as(IP),atom.ctypes.data_as(IP),
             *(a.ctypes.data_as(CP) for a in (ex,co,coords,charges,s,h,g)))
    e,u=eigh(s)
    if e[0]<=1e-9:raise ValueError('Singular overlap')
    c=(u/e**.5)@u.T
    np.testing.assert_allclose(c.T@s@c,np.eye(n),atol=1e-12,rtol=0)
    enuc=sum(charges[i]*charges[j]/np.linalg.norm(coords[i]-coords[j]) for i,j in combinations(range(len(coords)),2))
    return c.T@h@c,np.einsum('ip,jq,kr,ls,ijkl->pqrs',c,c,c,c,g,optimize=True),enuc


def fci(job):
    mol,R=job
    h,g,c=integrals(mol,R)
    na={'H2':1,'HeH+':1,'LiH':2,'H4':2,'BeH2':3,'H2O':5}[mol]
    key=(len(h),na)
    if key not in SECTORS:SECTORS[key]=SectorHamiltonian(len(h),na,na)
    sec=SECTORS[key]
    if sec.dim<=36:
        energy,res=sec.lowest_dense(h,g,c)
    else:
        H=sec.action(h,g,c)
        op=LinearOperator((sec.dim,sec.dim),matvec=H,dtype=np.dtype(float))
        rng=np.random.default_rng(186)
        v,w=eigsh(op,k=1,which='SA',tol=1e-13,v0=rng.normal(size=sec.dim),ncv=min(30,sec.dim),maxiter=2000)
        energy,res=float(v[0]),float(np.linalg.norm(H(w[:,0])-v[0]*w[:,0]))
    if res>1e-8:raise ValueError((mol,R,energy,res))
    return mol,R,energy,res


def main():
    arc,out=map(Path,sys.argv[1:3])
    for R in [.45,.53,1.07,2.50]:
        got=integrals('H4',R)
        expect=s_integrals(np.arange(4)*R/BOHR_ANGSTROM,[1]*4,[STO3G_H]*4)
        for a,b in zip(got,expect):np.testing.assert_allclose(a,b,atol=1e-11,rtol=0)
    with ZipFile(arc) as z:
        a=next(n for n in z.namelist() if n.endswith('/prepared/samples.tsv'))
        rows=list(csv.DictReader(io.StringIO(z.read(a).decode()),delimiter='\t'))
    jobs=sorted({(r['system'],round(float(r['bondlengths']),8)) for r in rows})
    with ProcessPoolExecutor(max_workers=4) as pool:
        data=list(pool.map(fci,jobs,chunksize=24))
    assert len(data)==len(jobs) and len(set((m,r) for m,r,_,_ in data))==len(jobs)
    with out.open('w',newline='') as h:
        w=csv.writer(h);w.writerow(['system','R_angstrom','E_FCI_recomputed_Eh','residual_Eh']);w.writerows(data)
    print('Independent FCI completed:',len(data),'max residual:',max(r[3] for r in data))


if __name__=='__main__':main()
