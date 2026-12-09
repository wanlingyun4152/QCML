"""LiH/6-31G* sample-size study. One model per matched source seed."""
from pathlib import Path
import os,sys,json,hashlib,csv,contextlib,concurrent.futures,multiprocessing,argparse
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[n]='1'
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'engine'))
def read(p):return json.loads(Path(p).read_text())
def save(p,v):
    p=Path(p);tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(v,indent=2,allow_nan=False));os.replace(tmp,p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def csvwrite(p,rows):
    with Path(p).open('w',newline='',encoding='utf-8') as f:
        dw=csv.DictWriter(f,fieldnames=list(rows[0]));dw.writeheader();dw.writerows(rows)
def choose(x,k,rule):
    # R is discretized at 0.0001 A for deterministic tie-breaking; includes 1.5475 A.
    x=[int(round(10000*float(z))) for z in x];assert x==sorted(set(x)) and 1<=k<=len(x)
    if k==1:
        target=15500 if rule=='nested' else (x[0]+x[-1])/2
        return [min(range(len(x)),key=lambda j:(abs(x[j]-target),x[j]))]
    if rule=='nested':
        r=[0,len(x)-1]
        while len(r)<k:r.append(max((j for j in range(len(x)) if j not in r),key=lambda j:(min(abs(x[j]-x[i]) for i in r),-x[j])))
    elif rule=='grid':
        r=[]
        for a in range(k):
            t=(k-1-a)*x[0]+a*x[-1]
            r.append(min((j for j in range(len(x)) if j not in r),key=lambda j:(abs((k-1)*x[j]-t),x[j])))
    else:raise ValueError(rule)
    return sorted(r)
def setup():
    import numpy as np
    prot=read(ROOT/'protocol.json');m=read(ROOT/'inputs/lih_631gstar/manifest.json')
    root=ROOT/'inputs/lih_631gstar';assert sha(root/'manifest.json')==prot['target_manifest_sha256']
    # The design uses only indices and R; it does not load target amplitudes.
    with np.load(root/'train.npz',allow_pickle=False) as z:t=z['index'].tolist();x=z['R_angstrom'].tolist()
    with np.load(root/'val.npz',allow_pickle=False) as z:v=z['index'].tolist();y=z['R_angstrom'].tolist()
    assert t==m['split_indices']['train'] and v==m['split_indices']['val'] and not set(t)&set(v+m['split_indices']['test'])
    designs=[];unique={}
    def add(nv,k,rule,rr,vv):
        ident=tuple(t[j] for j in rr); vid=tuple(v[j] for j in vv);key=f'v{nv:02d}_t'+'-'.join(map(str,ident))
        rec=dict(n_val=nv,n_train=k,layout=rule,fit_key=key,train_rows=rr,train_indices=list(ident),train_R_A=[x[j] for j in rr],val_rows=vv,val_indices=list(vid),val_R_A=[y[j] for j in vv])
        designs.append(rec)
        if key not in unique:unique[key]=rec
        else:assert unique[key]['val_indices']==list(vid)
    for cfg in (prot['study_v30'],prot['study_v03']):
        nv=cfg['n_val'];vv=choose(y,nv,'grid') if nv<len(v) else list(range(len(v)))
        for k in cfg['sizes']:
            for rule in prot['rules']:add(nv,k,rule,choose(x,k,rule),vv)
        if cfg['singleton_all_available']:
            for j in range(len(x)):add(nv,1,'single_'+str(t[j]),[j],vv)
    return designs,unique
def work(job):
    import numpy as np
    from ft.train import seed_all,fit_arrays
    from ft.io import read_weights,checked
    from ft.model import FeatureTransformer,predict
    from ft.data import train_val,load_split
    out,d,seed=job
    p=read(ROOT/'protocol.json');root=ROOT/'inputs/lih_631gstar';folder=Path(out)/d['fit_key']/f'seed{seed}';folder.mkdir(parents=True,exist_ok=True)
    src=ROOT/'source17/transformer'/f'seed{seed}/best.pt';checked(src,p['source_sha256'][str(seed)]);checked(root/'manifest.json',p['target_manifest_sha256'])
    guard=dict(protocol_sha=sha(ROOT/'protocol.json'),runner_sha=sha(__file__),seed=seed,sha_source=sha(src),train_indices=d['train_indices'],val_indices=d['val_indices'])
    if (folder/'done.json').exists():
        if read(folder/'done.json')['guard']!=guard:raise RuntimeError('existing fit does not match selection')
        return d['fit_key'],seed
    seal=read(root/'manifest.json')['split_indices']['test']
    assert set(d['train_indices']).isdisjoint(d['val_indices']+seal) and set(d['val_indices']).isdisjoint(seal)
    data=train_val(p['task'],root); blocks={}
    for split,ids in [('train',d['train_rows']),('val',d['val_rows'])]:
        z=data[split];blocks[split]={k:v[ids].copy() if isinstance(v,np.ndarray) else v for k,v in z.items()}
        assert blocks[split]['index'].tolist()==d[split+'_indices']
    seed_all(900000+seed,1);save(folder/'selection.json',d)
    with (folder/'fit.log').open('w') as stream,contextlib.redirect_stdout(stream):
        res=fit_arrays(blocks,read_weights(src),p['architecture'],seed,p['training'],folder)
    save(folder/'training_result.json',res);assert res['test_labels_opened'] is False and res['checkpoint_reload_passed']
    c=read(folder/'best_meta.json');checked(folder/'best.pt',c['weights_sha256'])
    test=load_split(p['task'],root,'test',allow_test=True);model=FeatureTransformer(14,434,**p['architecture']);model.load_state_dict(read_weights(folder/'best.pt'),strict=True)
    y=predict(model,test['x']);assert y.shape==(30,434)
    np.savez_compressed(folder/'test_predictions.npz',theta_pred=y,index=test['index'],R_angstrom=test['raw'][:,0])
    save(folder/'done.json',{'guard':guard,'best_epoch':c['epoch'],'epochs_run':res['epochs_completed'],'selected_val_MSE':c['value'],'test_prediction_sha':sha(folder/'test_predictions.npz')})
    return d['fit_key'],seed
def main():
    a=argparse.ArgumentParser();a.add_argument('--out',type=Path,default=ROOT/'runs');a.add_argument('--workers',type=int,default=4);a.add_argument('--validation',type=int,choices=[3,30]);a.add_argument('--n',type=int);a.add_argument('--layout');a.add_argument('--seed',type=int,choices=[0,1,2]);args=a.parse_args()
    designs,_=setup();sel=[d for d in designs if (args.validation is None or args.validation==d['n_val']) and (args.n is None or args.n==d['n_train']) and (args.layout is None or args.layout==d['layout'])]
    if not sel:raise ValueError('No matching predeclared design')
    uniq={d['fit_key']:d for d in reversed(sel)}
    priority=lambda d:(0 if d['n_val']==30 and d['n_train']==16 else 1 if d['n_val']==30 and d['layout'] in ('grid','nested') and d['n_train']<=6 else 2 if d['n_val']==3 and d['n_train'] in (2,3,4,5,6) else 3,d['n_train'],d['n_val'],d['fit_key'])
    jobs=[(str(args.out.resolve()),d,sd) for d in sorted(uniq.values(),key=priority) for sd in ([args.seed] if args.seed is not None else [0,1,2])]
    print('target fits',len(jobs),flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn')) as exe:
        futs=[exe.submit(work,j) for j in jobs]
        for f in concurrent.futures.as_completed(futs):print(*f.result(),flush=True)
if __name__=='__main__':main()
