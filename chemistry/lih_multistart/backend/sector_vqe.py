#!/usr/bin/env python3
"""QCML fixed-particle sector backend: read-only reference reuse, gated pilot.
No FCI recomputation, no old ML checkpoint loading, no claim of qualified labels.
"""
from pathlib import Path
import argparse
import csv
import datetime
import hashlib
import importlib
import json
import os
import platform
import sys
import tarfile
import tempfile
import time
import traceback
import zipfile

VERSION='sector_vqe_stage3_v1'
CAP=12*1024**2

def root():return Path(__file__).resolve().parent

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))

def write(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');tmp.replace(p)

def safe_parent(p,protected):
    p=Path(p).expanduser().resolve()
    for r in protected:
        r=Path(r).expanduser().resolve()
        if r==p or r in p.parents:raise ValueError('Output under protected root '+str(r))
    p.mkdir(parents=True,exist_ok=True);return p

def code_hashes():
    paths=[root()/'sector_vqe.py']+list((root()/'qsector').glob('*.py'))+list((root()/'tests').glob('*.py'))+list((root()/'legacy_algebra').glob('*'))+list((root()/'scripts').glob('*'))
    return {str(p.relative_to(root())):sha(p) for p in sorted(paths) if p.is_file() and not p.is_symlink()}

def environment():
    r={'python':sys.version,'executable':sys.executable,'platform':platform.platform(),'imports':{}}
    for n in ('numpy','scipy','pyscf'):
        try:
            x=importlib.import_module(n);r['imports'][n]={'ok':True,'version':str(x.__version__)}
        except Exception as e:r['imports'][n]={'ok':False,'error':repr(e)}
    r['ready']=all(v['ok'] for v in r['imports'].values());return r

def expected_indices():return (0,2,4,5,7,9,10,12,14)

def tasks():
    return [{'index':j,'reference_index':i,'family':f,'layers':k,'seed':0,'init_scale':0.001,
             'maxiter':150,'method':'L-BFGS-B','ftol':1e-12,'gtol':1e-6,'maxls':40}
            for j,(i,f,k) in enumerate((i,f,k) for i in expected_indices() for f,k in [('uccsd',1),('kupccgsd',3)])]

def ref_files(ref,i):
    d=Path(ref)/'runs'/('task_%02d'%i)
    return {n:d/n for n in ['status.json','result.json','reference_integrals.npz','full_ci.npy']}

def prepare(ref,out_parent):
    ref=Path(ref).expanduser().resolve()
    if not (ref/'plan.json').is_file():raise ValueError('Reference plan missing')
    parent=safe_parent(out_parent,[root(),ref]);rplan=read(ref/'plan.json')
    if len(rplan.get('tasks',[]))!=15:raise ValueError('Expected original 15 reference tasks')
    locks={}
    for i in range(15):
        fp=ref_files(ref,i)
        if not all(p.is_file() for p in fp.values()):raise ValueError('Missing completed reference files task_%02d'%i)
        stat,res=read(fp['status.json']),read(fp['result.json'])
        if stat.get('status')!='COMPLETED_REFERENCE_ONLY' or not res['full_FCI']['numerical_checks_passed']:raise ValueError('Reference not accepted task_%02d'%i)
        t=res['task'];expect=rplan['tasks'][i]
        if t!=expect or t['electrons']!=4 or t['ncore']!=0 or t['spin']!=0:raise ValueError('Reference task definition mismatch')
        for name in ('reference_integrals.npz','full_ci.npy'):
            if fp[name].stat().st_size>64*1024**2:raise ValueError('Reference file exceeds bound')
        hashes={k:sha(v) for k,v in fp.items()}
        if hashes['reference_integrals.npz']!=res['integrals_sha256'] or hashes['full_ci.npy']!=res['ci_sha256']:raise ValueError('Reference numerical-file hash mismatch')
        locks[str(i)]={'files':hashes,'task':t}
    suite=Path(tempfile.mkdtemp(prefix='qcml_sector_stage3_',dir=str(parent)))
    (suite/'logs').mkdir();(suite/'runs').mkdir()
    plan={'version':VERSION,'created_UTC':datetime.datetime.now(datetime.timezone.utc).isoformat(),
          'reference_suite':str(ref),'reference_plan_sha256':sha(ref/'plan.json'),'reference_locks':locks,
          'code_sha256':code_hashes(),'tasks':tasks(),'no_FCI_reoptimization':True,
          'final_ML_test_evaluated':False,'historical_parameter_orbital_mapping_validated':False,
          'purpose':'backend validation plus 18 short VQE optimization pilots; not released training labels',
          'orbital_convention':'reuse stage2 canonical energy-sorted RHF MO; no frozen core or point-group pruning',
          'operator_convention':'uploaded spin-adapted real coefficient-normalized pools; sym_reduce=False; exact exp(sum) per layer'}
    write(suite/'plan.json',plan);print('suite_dir = '+str(suite));return suite

def locked_plan(suite):
    p=read(Path(suite)/'plan.json')
    if p['code_sha256']!=code_hashes():raise RuntimeError('Code changed since prepare; do not overwrite or bypass')
    if sha(Path(p['reference_suite'])/'plan.json')!=p['reference_plan_sha256']:raise RuntimeError('Reference plan changed')
    return p

def load_reference(plan,index):
    import numpy as np
    from qsector.sector import Sector,PySCFHamiltonian
    fp=ref_files(plan['reference_suite'],index);lock=plan['reference_locks'][str(index)]
    for name,p in fp.items():
        if sha(p)!=lock['files'][name]:raise RuntimeError('Reference changed: '+str(p))
    res=read(fp['result.json']);n=res['task']['expected_spatial_orbitals']
    with zipfile.ZipFile(fp['reference_integrals.npz']) as z:
        if sum(x.file_size for x in z.infolist())>128*1024**2:raise ValueError('NPZ uncompressed-size cap')
    with np.load(fp['reference_integrals.npz'],allow_pickle=False) as z:
        h=np.array(z['h1_mo']);eri=np.array(z['eri_chemist']);enuc=float(z['enuc']);occ=np.array(z['mo_occ'])
    ci=np.load(fp['full_ci.npy'],allow_pickle=False)
    if h.shape!=(n,n) or eri.shape!=(n,)*4 or not np.isfinite(h).all() or not np.isfinite(eri).all():raise ValueError('Bad integral shape or nonfinite values')
    if not np.array_equal(occ,np.array([2.,2.]+[0.]*(n-2))):raise ValueError('HF occupation is not expected prefix')
    if np.iscomplexobj(h) or np.iscomplexobj(eri) or np.iscomplexobj(ci):raise ValueError('Complex input not supported in real pilot')
    s=Sector(n);ham=PySCFHamiltonian(s,h,eri,enuc)
    if ci.shape!=s.shape or not np.isfinite(ci).all():raise ValueError('CI shape/value mismatch')
    return res,s,ham,ci.reshape(-1),h,eri,enuc

def reference_check(res,s,ham,ci):
    import numpy as np
    e0=res['full_FCI']['E_total_Eh'];hp=ham.apply(ci);n=float(ci@ci)
    e=float(ci@hp/n);r=float(np.linalg.norm(hp-e0*ci));ehf=float(s.hf()@ham.apply(s.hf()));ss=ham.spin_square(ci)
    checks={'FCI_energy_reproduced':abs(e-e0)<1e-8,'FCI_residual':r<1e-6,'CI_norm':abs(n-1)<1e-8,
            'FCI_singlet':abs(ss)<1e-6,'HF_energy_reproduced':abs(ehf-res['RHF_energy_Eh'])<1e-8}
    row={'reference_index':res['task']['index'],'basis':res['task']['basis'],'R_angstrom':res['task']['R_angstrom'],
         'n_spatial':s.norb,'dimension':s.dimension,'FCI_energy_difference_Eh':e-e0,'FCI_residual_Eh':r,'S2':ss,
         'HF_energy_difference_Eh':ehf-res['RHF_energy_Eh'],'checks':{k:bool(v) for k,v in checks.items()}}
    if not all(checks.values()):raise RuntimeError('Reference action mismatch: '+json.dumps(row))
    return row

def set_threads(threads):
    if not 1<=threads<=16:raise ValueError('threads must be 1..16')
    from pyscf import lib
    lib.num_threads(threads)

def preflight(suite,threads):
    import numpy as np
    from qsector.algebra import pool
    from qsector.sector import CompiledPool
    from qsector.ansatz import Ansatz
    from qsector.validation import algebra_equivalence,original_hamiltonian,jw_matrix,check_states_and_gradient
    suite=Path(suite).resolve();plan=locked_plan(suite);out=suite/'preflight';out.mkdir(exist_ok=False)
    status={'status':'RUNNING','stage':'environment','environment':environment(),'FCI_reoptimized':False,'VQE_optimized':False}
    write(out/'status.json',status)
    try:
        if not status['environment']['ready']:raise RuntimeError('Missing physical dependencies, nothing installed')
        set_threads(threads);status['stage']='reference_action';write(out/'status.json',status);print('preflight: reference Hamiltonian action checks',flush=True);refs=[]
        for i in range(15):
            res,s,h,ci,h1,eri,enuc=load_reference(plan,i);refs.append(reference_check(res,s,h,ci))
        write(out/'reference_checks.json',refs)
        status['stage']='legacy_algebra';write(out/'status.json',status);print('preflight: original algebra/JW comparison',flush=True);write(out/'algebra_checks.json',algebra_equivalence())
        res,s,h,ci,h1,eri,enuc=load_reference(plan,2)
        status['stage']='full_Fock_Hamiltonian';write(out/'status.json',status);print('preflight: full-Fock small Hamiltonian',flush=True);full=jw_matrix(original_hamiltonian(h1,eri,enuc),12);idx,sign=s.full_embedding()
        rng=np.random.default_rng(812);Hchecks=[]
        for k in range(3):
            v=rng.normal(size=s.dimension);v/=np.linalg.norm(v);f=np.zeros(4096);f[idx]=sign*v
            yf=full@f;fold=sign*yf[idx];difference=float(abs(fold-h.apply(v)).max());outside=yf.copy();outside[idx]=0
            leakage=float(np.linalg.norm(outside))
            if difference>1e-10 or leakage>1e-10:raise RuntimeError('Full-Fock Hamiltonian mismatch')
            Hchecks.append({'max_action_difference':difference,'outside_sector_norm':leakage})
        write(out/'hamiltonian_checks.json',Hchecks)
        status['stage']='state_gradient';write(out/'status.json',status);print('preflight: five ansatz state/gradient checks',flush=True);sg=[]
        for f,k in [('uccsd',1),('uccgsd',1),('kupccgsd',1),('kupccgsd',2),('kupccgsd',3)]:
            sg.append(check_states_and_gradient(h,s,f,k))
        write(out/'state_gradient_checks.json',sg)
        status['stage']='large_space_action';write(out/'status.json',status);print('preflight: 16/19-orbital directional derivatives',flush=True);large=[]
        for i in (7,12):
            res,s,h,ci,_,_,_=load_reference(plan,i)
            for f,k in [('uccsd',1),('kupccgsd',3)]:
                ts=time.perf_counter();ops,labels=pool(s.norb,2,f);cp=CompiledPool(s,ops);a=Ansatz(cp,h,k)
                rng=np.random.default_rng(6);t=rng.normal(0,.003,size=a.nparams);e,g=a.value_grad(t);v=a.state(t)
                d=rng.normal(size=a.nparams);d/=np.linalg.norm(d);eps=2e-5
                fd=(a.energy(t+eps*d)-a.energy(t-eps*d))/(2*eps);err=float(abs(fd-g@d));ss=h.spin_square(v)
                good=err<1e-6 and abs(v@v-1)<1e-8 and abs(ss)<1e-6 and e>=res['full_FCI']['E_total_Eh']-1e-7
                row={'n_spatial':s.norb,'family':f,'layers':k,'parameters':a.nparams,'dimension':s.dimension,'pool_nonzeros':cp.entries,
                     'E_Eh':e,'S2':ss,'norm2':float(v@v),'directional_gradient_error':err,'seconds':time.perf_counter()-ts,'passed':bool(good)}
                large.append(row);write(out/'large_space_checks.json',large)
                if not good:raise RuntimeError('Large-space preflight failed')
        status.update(status='PASSED',stage='complete',historical_labels_validated=False)
    except Exception as e:
        status.update(status='FAILED',error=repr(e),traceback=traceback.format_exc());raise
    finally:write(out/'status.json',status)
    print('preflight_status = PASSED')

def optimize_model(a,task,out):
    import numpy as np
    from scipy.optimize import minimize
    out=Path(out);rng=np.random.default_rng(task['seed']);x0=rng.normal(0,task['init_scale'],size=a.nparams)
    ncall=0;latest={};start=time.perf_counter()
    logfile=(out/'history.tsv').open('w',newline='');w=csv.writer(logfile,delimiter='\t');w.writerow(['evaluation','seconds','E_Eh','grad_inf','quadrature_max_order'])
    def fun(x):
        nonlocal ncall,latest
        E,g=a.value_grad(x);ncall+=1
        if not np.isfinite(E) or not np.isfinite(g).all():raise RuntimeError('Nonfinite objective or gradient')
        latest={'E':E,'gmax':float(abs(g).max()),'x':x.copy()}
        w.writerow([ncall,time.perf_counter()-start,E,latest['gmax'],max(a.last_quadrature['orders_last_to_first'])]);logfile.flush()
        return E,g
    def callback(xk):
        # Save candidate only; never label it converged without final checks.
        np.save(out/'latest_parameters.npy',np.asarray(xk),allow_pickle=False)
    try:
        result=minimize(fun,x0,method='L-BFGS-B',jac=True,callback=callback,
                        options={'maxiter':task['maxiter'],'ftol':task['ftol'],'gtol':task['gtol'],'maxls':task['maxls'],'maxcor':20})
    finally:logfile.close()
    e,g=a.value_grad(result.x);return result,e,g,time.perf_counter()-start

def run(suite,index,threads):
    import numpy as np
    from qsector.algebra import pool
    from qsector.sector import CompiledPool
    from qsector.ansatz import Ansatz
    suite=Path(suite).resolve();plan=locked_plan(suite)
    if read(suite/'preflight/status.json').get('status')!='PASSED':raise RuntimeError('Preflight not passed; do not bypass')
    if not 0<=index<len(plan['tasks']):raise ValueError('Array index outside plan')
    task=plan['tasks'][index];out=suite/'runs'/('pilot_%02d'%index);out.mkdir(exist_ok=False)
    status={'status':'RUNNING','stage':'load_reference','task':task,'started':time.time(),'environment':environment()};write(out/'status.json',status)
    try:
        if not status['environment']['ready']:raise RuntimeError('Dependency import failed')
        set_threads(threads);res,s,h,ci,_,_,_=load_reference(plan,task['reference_index']);reference_check(res,s,h,ci)
        ts=time.perf_counter();ops,labels=pool(s.norb,2,task['family']);cp=CompiledPool(s,ops);a=Ansatz(cp,h,task['layers']);compile_seconds=time.perf_counter()-ts
        param_meta=[]
        for l in range(task['layers']):
            for j,(op,label) in enumerate(zip(ops,labels)):
                param_meta.append({'parameter_index':len(param_meta),'layer':l,'base_index':j,'label':label,
                    'terms':[{'word':[list(v) for v in t],'coefficient':float(c)} for t,c in sorted(op.terms.items())]})
        write(out/'parameter_map.json',param_meta);status['stage']='optimization';write(out/'status.json',status)
        opt,e,g,secs=optimize_model(a,task,out);v=a.state(opt.x);norm=float(v@v);ss=h.spin_square(v)
        gap=e-res['full_FCI']['E_total_Eh'];fidelity=float((v@ci)**2/(norm*(ci@ci)))
        inv=abs(norm-1)<1e-8 and abs(ss)<1e-6 and gap>=-1e-7 and np.isfinite(g).all()
        if not inv:raise RuntimeError('Post-optimization physical invariant failed')
        gmax=float(abs(g).max());stationary=gmax<1e-5
        np.savez_compressed(out/'pilot_state_parameters.npz',theta=opt.x,state_ci=v.reshape(s.shape))
        result={'task':task,'reference_task':res['task'],'n_spatial':s.norb,'dimension':s.dimension,'n_parameters':a.nparams,
                'E_total_Eh':e,'E_full_FCI_Eh':res['full_FCI']['E_total_Eh'],'E_minus_full_FCI_Eh':gap,
                'fidelity_to_saved_full_FCI':fidelity,'norm2':norm,'S2':ss,'gradient_infinity_norm':gmax,
                'optimizer_success':bool(opt.success),'optimizer_status':int(opt.status),'optimizer_message':str(opt.message),
                'iterations':int(opt.nit),'evaluations':int(opt.nfev),'stationary_1e_5':stationary,
                'optimization_converged':bool(opt.success and stationary),'physical_invariants_passed':bool(inv),
                'quadrature':a.last_quadrature,'compile_seconds':compile_seconds,'optimization_seconds':secs,
                'pool_nonzeros':cp.entries,'final_parameters_sha256':sha(out/'pilot_state_parameters.npz'),
                'parameter_map_sha256':sha(out/'parameter_map.json'),'reference_inputs':plan['reference_locks'][str(task['reference_index'])],
                'FCI_reoptimized':False,'final_ML_test_evaluated':False,'qualified_training_label':False,
                'scope':'Single-start 150-iteration VQE pilot; no new multi-geometry training dataset; no historical theta mapping certified'}
        write(out/'result.json',result)
        status.update(status='COMPLETED_PILOT',stage='complete',optimization_converged=result['optimization_converged'])
    except Exception as ex:
        status.update(status='FAILED',error=repr(ex),traceback=traceback.format_exc());raise
    finally:status['finished']=time.time();write(out/'status.json',status)
    print('pilot_status = COMPLETED_PILOT; optimization_converged = '+str(result['optimization_converged']))

def collect(suite):
    suite=Path(suite).resolve();plan=read(suite/'plan.json');out=Path(tempfile.mkdtemp(prefix='qcml_sector_audit_',dir=str(suite.parent)))
    budget=10*1024**2;used=0;manifest=[];summary=[]
    paths=[suite/'plan.json',suite/'slurm_jobs.txt']
    for p in sorted((suite/'preflight').glob('*.json')):paths.append(p)
    paths += sorted((suite/'logs').glob('*'))
    for t in plan['tasks']:
        d=suite/'runs'/('pilot_%02d'%t['index']);st=read(d/'status.json') if (d/'status.json').is_file() else {'status':'MISSING'}
        rr=read(d/'result.json') if (d/'result.json').is_file() else {}
        summary.append({'index':t['index'],'reference_index':t['reference_index'],'family':t['family'],'layers':t['layers'],
                        'status':st['status'],'optimization_converged':rr.get('optimization_converged'),
                        'E_total_Eh':rr.get('E_total_Eh'),'E_minus_full_FCI_Eh':rr.get('E_minus_full_FCI_Eh'),
                        'gradient_inf':rr.get('gradient_infinity_norm'),'seconds':rr.get('optimization_seconds')})
        paths += [d/n for n in ('status.json','result.json','history.tsv')]
    # No operator maps, state vectors, input integrals or checkpoints in the upload archive.
    for p in paths:
        rel=str(p.relative_to(suite));entry={'path':rel}
        if not p.is_file():entry['status']='MISSING'
        elif p.is_symlink():entry['status']='SKIP_SYMLINK'
        elif p.stat().st_size>2*1024**2:entry['status']='SKIP_FILE_CAP'
        elif used+p.stat().st_size>budget:entry['status']='SKIP_BUDGET'
        else:
            data=p.read_bytes();dest=out/rel;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(data);used+=len(data)
            entry.update(status='INCLUDED',bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
        manifest.append(entry)
    write(out/'collection_manifest.json',manifest);write(out/'summary.json',summary)
    with (out/'summary.tsv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]),delimiter='\t');w.writeheader();w.writerows(summary)
    allcomplete=all(x['status']=='COMPLETED_PILOT' for x in summary)
    state='COMPLETED_PILOTS' if allcomplete else 'INCOMPLETE_OR_FAILED'
    write(out/'collection_status.json',{'status':state,'planned':len(summary),'completed':sum(x['status']=='COMPLETED_PILOT' for x in summary),
        'optimization_converged':sum(x['optimization_converged'] is True for x in summary),'qualified_training_labels':0})
    dest=Path(str(out)+'.tar.gz');tmp=Path(str(dest)+'.partial')
    with tarfile.open(tmp,'w:gz') as tf:tf.add(out,arcname=out.name)
    if tmp.stat().st_size>CAP:tmp.unlink();raise RuntimeError('Archive exceeds 12 MiB; not published')
    tmp.replace(dest);print('audit_tarball = '+str(dest));print('collection_status = '+state);print('audit_KiB = %.3f'%(dest.stat().st_size/1024))
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='cmd',required=True)
    sub.add_parser('check-env')
    a=sub.add_parser('prepare');a.add_argument('--reference-suite',required=True);a.add_argument('--out-parent',required=True)
    a=sub.add_parser('preflight');a.add_argument('--suite',required=True);a.add_argument('--threads',type=int,default=1)
    a=sub.add_parser('run');a.add_argument('--suite',required=True);a.add_argument('--index',type=int,required=True);a.add_argument('--threads',type=int,default=1)
    a=sub.add_parser('collect');a.add_argument('--suite',required=True)
    x=p.parse_args()
    if x.cmd=='check-env':
        e=environment();print(json.dumps(e,indent=2));return 0 if e['ready'] else 2
    if x.cmd=='prepare':prepare(x.reference_suite,x.out_parent)
    elif x.cmd=='preflight':preflight(x.suite,x.threads)
    elif x.cmd=='run':run(x.suite,x.index,x.threads)
    else:collect(x.suite)
    return 0

if __name__=='__main__':sys.exit(main())
