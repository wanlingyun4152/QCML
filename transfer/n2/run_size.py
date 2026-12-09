"""Frozen training-size experiment. Usage: python run_size.py --workers 3"""
import argparse, concurrent.futures, contextlib, csv, hashlib, json, multiprocessing, os, sys
from pathlib import Path
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS']:
    os.environ[name]='1'
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'engine'))
def load(f):return json.loads(Path(f).read_text())
def save(f,d):Path(f).write_text(json.dumps(d,indent=2,allow_nan=False))
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def pick(index,k,scheme):
    """Choose by geometry only on the uniform 0.05 A grid; ties prefer shorter R."""
    x=[int(v) for v in index]
    if sorted(set(x))!=x or not 2<=k<=len(x):raise ValueError((x,k))
    if scheme=='nested':
        ids=[0,len(x)-1]
        while len(ids)<k:
            ids.append(max((j for j in range(len(x)) if j not in ids),
                key=lambda j:(min(abs(x[j]-x[m]) for m in ids),-x[j])))
    elif scheme=='grid':
        ids=[]
        for a in range(k):
            target=(k-1-a)*x[0]+a*x[-1]
            ids.append(min((j for j in range(len(x)) if j not in ids),
                key=lambda j:(abs((k-1)*x[j]-target),x[j])))
    else:raise ValueError(scheme)
    return sorted(ids)
def fit_job(task):
    outbase,scheme,k,seed=task
    import numpy as np
    from ft.train import seed_all,fit_arrays
    from ft.data import train_val
    from ft.io import checked,read_weights
    from qcml14 import evaluate
    prot=load(ROOT/'protocol.json'); root=ROOT/'inputs/n2'
    folder=Path(outbase)/scheme/('n%02d'%k)/('seed%d'%seed)
    folder.mkdir(parents=True,exist_ok=True)
    # A completed run may be reused only if it belongs to this exact protocol and source.
    cfg={'k':k,'scheme':scheme,'seed':seed,'source_sha256':prot['source_sha256'][str(seed)],'protocol_sha256':sha(ROOT/'protocol.json'),'target_manifest_sha256':prot['target_data_sha256'],'runner_sha256':sha(Path(__file__))}
    if (folder/'done.json').is_file():
        if load(folder/'done.json')['config']!=cfg:raise ValueError('Existing run does not match '+str(folder))
        return scheme,k,seed,load(folder/'test_metrics.json')['energy_RMSE_mHa']
    checked(root/'manifest.json',prot['target_data_sha256'])
    source=ROOT/'source17/transformer'/('seed%d'%seed)/'best.pt';checked(source,prot['source_sha256'][str(seed)])
    seed_all(900000+seed,1);blocks=train_val('n2',root);full=blocks['train'];ids=pick(full['index'],k,scheme)
    selected={n:(v[ids].copy() if isinstance(v,np.ndarray) else v) for n,v in full.items()};selected['parent_array_sha256']=full['array_sha256']
    m=load(root/'manifest.json');idx=selected['index'].tolist()
    assert set(idx)<=set(m['split_indices']['train']) and not set(idx)&(set(m['split_indices']['val'])|set(m['split_indices']['test'])) and len(set(idx))==k
    save(folder/'subset.json',dict(cfg,train_indices=idx,bond_lengths_A=selected['raw'][:,0].tolist(),
        validation_indices=m['split_indices']['val'],test_indices=m['split_indices']['test']))
    with (folder/'run.log').open('w') as filed,contextlib.redirect_stdout(filed):
        tr=fit_arrays({'train':selected,'val':blocks['val']},read_weights(source),prot['architecture'],seed,prot['training'],folder)
        save(folder/'training_result.json',tr)
        plan={'datasets':{'n2':str(root)},'dataset_identity':{'n2':{'manifest_sha256':prot['target_data_sha256']}},'architecture':prot['architecture']}
        val=evaluate(plan,{'task':'n2','seed':seed},folder)
        assert val['samples']==9 and val['prediction_VQE_steps']==0
    save(folder/'done.json',{'config':cfg,'best_epoch':tr['best_epoch'],'test_metrics_sha256':sha(folder/'test_metrics.json')})
    return scheme,k,seed,val['energy_RMSE_mHa']
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=3);ap.add_argument('--out',type=Path,default=ROOT/'runs');args=ap.parse_args()
    if args.workers<1:raise ValueError('workers')
    p=load(ROOT/'protocol.json')
    # Begin with one full-size reproducibility control; the evaluation grid and both designs are fixed.
    order=[('nested',35,0)]
    order += [(s,k,seed) for k in [4,8,16,12,24,6,2,35] for s in ['nested','grid'] if k in p[s+'_sizes'] for seed in p['seeds'] if (s,k,seed) not in order]
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn')) as ex:
        futs={ex.submit(fit_job,(str(args.out.resolve()),s,k,seed)):(s,k,seed) for s,k,seed in order}
        for f in concurrent.futures.as_completed(futs):
            try: print('completed:',*f.result(),flush=True)
            except BaseException:
                print('failed:',futs[f],flush=True)
                for g in futs:g.cancel()
                raise
if __name__=='__main__': main()
