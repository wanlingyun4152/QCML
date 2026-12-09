"""Exploratory test of a few conventional interior-only two/three-geometry designs."""
import argparse,concurrent.futures,multiprocessing,math
from pathlib import Path
from run_study import ROOT,read,setup,work
from geometry_checks import extra_designs
def interior():
    import numpy as np
    primary,_=setup()
    p=ROOT/'inputs/lih_631gstar';rules=read(ROOT/'interior_checks.json')
    with np.load(p/'train.npz',allow_pickle=False) as z:x=z['R_angstrom'].tolist();ix=z['index'].tolist()
    out=[]
    for nv in [30,3]:
        base=next(r for r in primary if r['n_val']==nv)
        for k in (2,3):
            targets={'chebyshev':[(x[0]+x[-1])/2-(x[-1]-x[0])/2*math.cos((2*j-1)*math.pi/(2*k)) for j in range(1,k+1)],
                     'legendre':list(np.mean([x[0],x[-1]])+(x[-1]-x[0])/2*np.polynomial.legendre.leggauss(k)[0])}
            if k==3:
                targets['trim10_mid']=[x[0]+.1*(x[-1]-x[0]),(x[0]+x[-1])/2,x[-1]-.1*(x[-1]-x[0])]
                targets['trim10_anchor']=[x[0]+.1*(x[-1]-x[0]),rules['fixed_anchor_A'],x[-1]-.1*(x[-1]-x[0])]
            for name,t in targets.items():
                ids=[]
                for v in t:ids.append(min((i for i in range(len(x)) if i not in ids),key=lambda i:(round(abs(x[i]-v),12),x[i])))
                ids=sorted(ids);ji=[ix[i] for i in ids]
                assert x[0]<x[ids[0]]<x[ids[-1]]<x[-1]
                out.append(dict(n_val=nv,n_train=k,layout=name,fit_key=f'v{nv:02d}_t'+'-'.join(map(str,ji)),train_rows=ids,train_indices=ji,train_R_A=[x[i] for i in ids],**{a:base[a] for a in ['val_rows','val_indices','val_R_A']}))
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT/'runs');p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    _,standard=setup();known=set(standard)|{d['fit_key'] for d in extra_designs()};uni={d['fit_key']:d for d in interior() if d['fit_key'] not in known}
    jobs=[(str(a.out.resolve()),d,s) for d in uni.values() for s in range(3)];print('extra interior fits',len(jobs),flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn')) as ex:
        fs=[ex.submit(work,j) for j in jobs]
        for f in concurrent.futures.as_completed(fs):print(*f.result(),flush=True)
if __name__=='__main__':main()
