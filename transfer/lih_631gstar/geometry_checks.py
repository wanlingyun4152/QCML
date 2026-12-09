"""Supplemental geometry sensitivity: endpoints + each possible intermediate training point,
plus two two-point interior rules specified geometrically. The test split is never used to place a point."""
from run_study import ROOT,read,choose,setup,work
from pathlib import Path
import argparse, concurrent.futures,multiprocessing
def extra_designs():
    import numpy as np
    root=ROOT/'inputs/lih_631gstar';designs,primary=setup()
    with np.load(root/'train.npz',allow_pickle=False) as z: t=z['index'].tolist();x=z['R_angstrom'].tolist()
    xx=[int(round(10000*r)) for r in x]
    spec=read(ROOT/'geometry_checks.json');out=[]
    anchors={2:[],3:[]}
    for lo,hi in spec['two_point_percentiles']:
        coords=[]
        for a in [lo,hi]:
            numerator=(100-a)*xx[0]+a*xx[-1]
            coords.append(min(range(len(x)),key=lambda j:(abs(100*xx[j]-numerator),xx[j])))
        anchors[2].append((f'interior_{lo}_{hi}',coords))
    for j in range(1,len(x)-1):anchors[3].append(('ends_plus_'+str(t[j]),[0,j,len(x)-1]))
    for nv in [30,3]:
        v=next(d for d in designs if d['n_val']==nv)
        for k,sets in anchors.items():
            for name,ids in sets:
                ix=[t[j] for j in ids];key=f'v{nv:02d}_t'+'-'.join(map(str,ix))
                out.append(dict(n_val=nv,n_train=k,layout=name,fit_key=key,train_rows=ids,train_indices=ix,train_R_A=[x[j] for j in ids],**{h:v[h] for h in ('val_rows','val_indices','val_R_A')}))
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT/'runs');p.add_argument('--workers',type=int,default=3);a=p.parse_args()
    _,core=setup();ds=extra_designs();uni={d['fit_key']:d for d in ds if d['fit_key'] not in core}
    ds=sorted(uni.values(),key=lambda d:(0 if d['n_train']==3 and abs(d['train_R_A'][1]-1.5475)<.0001 else 1 if d['n_train']==2 else 2,d['n_val'],d['train_indices']))
    jobs=[(str(a.out.resolve()),d,s) for d in ds for s in (0,1,2)];print('additional fits',len(jobs),flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn')) as ex:
        fut=[ex.submit(work,j) for j in jobs]
        for f in concurrent.futures.as_completed(fut): print(*f.result(),flush=True)
if __name__=='__main__':main()
