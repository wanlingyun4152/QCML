"""Direct evaluation of QCML/VQE/same-basis FCI in the same determinant sector.
A cached CSR assembly exactly reproduces the sum of the original UCCSD generators.
"""
import argparse,json,os,time,sys,concurrent.futures,multiprocessing
from pathlib import Path
from functools import lru_cache
from run_study import ROOT,read,save,sha,csvwrite
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import expm_multiply
def fidelity(a,b):
    return float((a@b)**2/((a@a)*(b@b)))
def energy(h,s):
    return float((s@h.apply(s))/(s@s))
@lru_cache(maxsize=1)
def operator():
    from pyscf import lib
    from qcml14 import operators
    from ft.io import checked
    lib.num_threads(1);p=ROOT/'inputs/lih_631gstar';protocol=read(ROOT/'protocol.json');checked(p/'manifest.json',protocol['target_manifest_sha256']);m=read(p/'manifest.json')
    checked(p/'parameter_map.json',m['files_sha256']['parameter_map.json'])
    cp=operators(p,m); assert cp.sector.dimension==14400 and cp.nops==434 and m['layers']==1
    # Combine elements that share a determinant pair. This avoids sorting identical sparsity patterns for each sample.
    n=cp.sector.dimension;values,inv=np.unique(cp.rows.astype(np.int64)*n+cp.cols,return_inverse=True)
    row=(values//n).astype(np.int32);col=(values%n).astype(np.int32)
    ptr=np.r_[0,np.cumsum(np.bincount(row,minlength=n),dtype=np.int64)].astype(np.int32)
    W=sparse.coo_matrix((cp.data,(inv,cp.which)),shape=(len(values),cp.nops)).tocsr()
    def matrix(theta):
        t=np.asarray(theta,dtype=np.float64);assert t.shape==(434,) and np.isfinite(t).all()
        a=sparse.csr_matrix((W@t,col,ptr),shape=(n,n),copy=False);a.eliminate_zeros();return a
    # eliminate_zeros can modify shared arrays; do not share mutable indices/pointers between calls.
    def safe_matrix(theta):
        t=np.asarray(theta,dtype=np.float64);assert t.shape==(434,) and np.isfinite(t).all()
        return sparse.csr_matrix((W@t,col,ptr),shape=(n,n),copy=False)
    zero=cp.sector.hf()
    def state(theta):
        aa=safe_matrix(theta);return expm_multiply(aa,zero,traceA=0.0)
    q=np.random.default_rng(719).normal(0,.002,434);delta=safe_matrix(q)-cp.combine(q)
    err=float(np.max(abs(delta.data),initial=0))
    if err>1e-13:raise RuntimeError(('CSR generator assembly',err))
    return cp,state,err,len(values),W.nnz
@lru_cache(maxsize=1)
def references():
    from vendor.qsector.sector import PySCFHamiltonian
    from ft.io import checked
    from ft.data import load_split
    cp,state,err,_,_=operator();p=ROOT/'inputs/lih_631gstar';m=read(p/'manifest.json');te=load_split('lih_631gstar',p,'test',allow_test=True)
    refs=[]
    for j,(idx,r,theta) in enumerate(zip(te['index'],te['raw'][:,0],te['y'])):
        lock=m['references'][str(int(idx))];checked(p/lock['path'],lock['sha256']);assert lock['split']=='test' and float(r)==lock['R_angstrom']
        with np.load(p/lock['path'],allow_pickle=False) as z:
            h=PySCFHamiltonian(cp.sector,z[lock['h1_key']],z[lock['eri_key']],float(z[lock['constant_key']]))
            sf=np.ascontiguousarray(z['full_ci_aligned']).reshape(-1)
        sf=sf/np.linalg.norm(sf);hf=h.apply(sf);ef=float(sf@hf);res=float(np.linalg.norm(hf-ef*sf))
        sv=state(theta);ev=energy(h,sv)
        if abs(ev-lock['E_VQE_Eh'])>1e-8 or ev<ef-1e-8 or res>3e-6:
            raise ValueError((int(idx),ev,ef,lock['E_VQE_Eh'],res))
        refs.append((int(idx),float(r),theta,h,sv,sf,ev,ef,res,lock['E_VQE_Eh']))
    return refs
def validate(out):
    from vendor.qsector.ansatz import Ansatz
    cp,state,err,nnz,maps=operator();refs=references();rows=[];max_standard=0.;control=[]
    for j,(idx,r,theta,h,sv,sf,ev,ef,res,stored) in enumerate(refs):
        rows.append(dict(index=idx,R_A=r,E_VQE_Ha=ev,E_FCI_Ha=ef,VQE_minus_FCI_mHa=(ev-ef)*1e3,VQE_FCI_fidelity=fidelity(sv,sf),FCI_residual_norm_Ha=res,VQE_replay_diff_Ha=ev-stored))
        if j in (0,15,len(refs)-1):max_standard=max(max_standard,float(np.max(abs(Ansatz(cp,h,1).state(theta)-sv))))
    for seed in (0,1,2):
        old=ROOT/'published16'/f'seed{seed}'
        import csv
        with (old/'test_results.tsv').open() as f:orig=list(csv.DictReader(f,delimiter='\t'))
        z=np.load(old/'test_predictions.npz')['theta_pred'];errs=[[],[]];fs=[[],[]];dmax=0
        for j,(idx,r,theta,h,sv,sf,ev,ef,res,stored) in enumerate(refs):
            sp=state(z[j]);ep=energy(h,sp)
            dmax=max(dmax,abs(ep-float(orig[j]['E_QCML_Eh'])))
            if j in (0,29):max_standard=max(max_standard,float(np.max(abs(Ansatz(cp,h,1).state(z[j])-sp))))
            errs[0].append(1e3*(ep-ev));errs[1].append(1e3*(ep-ef));fs[0].append(fidelity(sp,sv));fs[1].append(fidelity(sp,sf))
        if dmax>1e-9:raise RuntimeError(('published checkpoint energy replay',seed,dmax))
        control.append(dict(seed=seed,VQE_RMSE_mHa=float(np.mean(np.square(errs[0]))**.5),FCI_RMSE_mHa=float(np.mean(np.square(errs[1]))**.5),VQE_minF=min(fs[0]),FCI_minF=min(fs[1]),max_pred_energy_diff_to_archive_Ha=dmax))
    assert max_standard<1e-11
    for e,expectedmean,expectedsd in [('VQE_RMSE_mHa',.03628,.01571),('FCI_RMSE_mHa',.05638,.01529)]:
        x=[d[e] for d in control];assert abs(np.mean(x)-expectedmean)<.000006 and abs(np.std(x,ddof=1)-expectedsd)<.000006
    out.mkdir(parents=True,exist_ok=True);csvwrite(out/'matched_references.csv',rows);csvwrite(out/'archived16_energy_replay.csv',control)
    save(out/'physics_verification.json',dict(determinants=cp.sector.dimension,n_parameters=cp.nops,generator_entries=cp.entries,union_entries=nnz,weights_map_entries=maps,compare_original_generator_max_abs=err,compare_original_state_max_abs=max_standard,max_fci_residual_norm_Ha=max(i['FCI_residual_norm_Ha'] for i in rows),max_VQE_replay_abs_Ha=max(abs(i['VQE_replay_diff_Ha']) for i in rows),vqe_minus_fci_RMSE_mHa=float(np.mean([i['VQE_minus_FCI_mHa']**2 for i in rows])**.5)))
    return control
def score(args):
    root,folder=args;fl=Path(root)/folder;done=read(fl/'done.json')
    guard=dict(fit_run=done['guard'],theta_hash=done['test_prediction_sha'],scorer_sha256=sha(__file__))
    if (fl/'scored.json').exists():
        if read(fl/'scored.json')['guard']!=guard:raise ValueError('stale evaluation')
        return folder
    assert sha(fl/'test_predictions.npz')==guard['theta_hash']
    with np.load(fl/'test_predictions.npz',allow_pickle=False) as z:
        idxs=z['index'];rs=z['R_angstrom'];yh=z['theta_pred']
    _,state,_,_,_=operator();refs=references();rows=[]
    for j,(idx,r,th,h,sv,sf,ev,ef,res,stored) in enumerate(refs):
        assert idxs[j]==idx and rs[j]==r
        s=state(yh[j]);ep=energy(h,s);fv=fidelity(s,sv);ff=fidelity(s,sf)
        if min(fv,ff)<0 or max(fv,ff)>1+1e-10 or ep<ef-1e-8:raise RuntimeError((idx,ep,ef,fv,ff))
        rows.append(dict(index=idx,R_A=r,E_QCML_Ha=ep,E_VQE_Ha=ev,E_FCI_Ha=ef,QCML_minus_VQE_mHa=(ep-ev)*1e3,QCML_minus_FCI_mHa=(ep-ef)*1e3,fidelity_to_VQE=fv,fidelity_to_FCI=ff,amplitude_RMSE=float(np.mean((yh[j].astype(float)-th)**2)**.5)))
    assert len(rows)==30
    csvwrite(fl/'physics.csv',rows);save(fl/'scored.json',{'guard':guard,'rows':30,'physics_sha':sha(fl/'physics.csv')})
    return folder
def main():
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['verify','score']);a.add_argument('--out',type=Path,default=ROOT/'runs');a.add_argument('--results',type=Path,default=ROOT/'results');a.add_argument('--workers',type=int,default=3);a.add_argument('--follow',action='store_true');args=a.parse_args()
    if args.mode=='verify':print(validate(args.results));return
    from run_study import setup
    expected=len(setup()[1])*3;processed=set();pending={};root=args.out.resolve()
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn')) as ex:
        while True:
            for f in sorted(root.glob('*/*/done.json')):
                rel=str(f.parent.relative_to(root))
                if rel not in processed and rel not in pending:pending[rel]=ex.submit(score,(str(root),rel))
            for rel,f in list(pending.items()):
                if f.done():print('scored',f.result(),flush=True);processed.add(rel);del pending[rel]
            if not pending and (not args.follow or len(processed)>=expected):break
            time.sleep(0.4)
if __name__=='__main__':main()
