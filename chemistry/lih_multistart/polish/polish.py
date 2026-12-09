#!/usr/bin/env python3
"""Targeted, non-overwriting stage4 gradient polish; one sequential Slurm job.
No SCF, Davidson/FCI, orbital gauge recomputation, neural network or ML test evaluation.
Parent records and physical/label acceptance thresholds are immutable.
"""
import argparse
import collections
import copy
import csv
import datetime
import getpass
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import traceback

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
CONTENT_CAP=20*1024**2
ARCHIVE_CAP=12*1024**2


def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p):
    p=Path(p)
    if p.is_symlink() or not p.is_file() or p.stat().st_size>8*1024**2:
        raise ValueError('Unsafe/missing/oversized JSON: '+str(p))
    return json.loads(p.read_text(encoding='utf-8'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1024**2),b''):h.update(block)
    return h.hexdigest()
def checked(p,h=None,cap=128*1024**2):
    p=Path(p)
    if p.is_symlink() or not p.is_file() or p.stat().st_size>cap:
        raise ValueError('Invalid file: '+str(p))
    actual=sha(p)
    if h is not None and actual!=h:raise ValueError('Hash mismatch: '+str(p))
    return actual

def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix='.'+p.name+'.',dir=str(p.parent))
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as f:json.dump(x,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
        os.replace(tmp,p)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

def table(p,rows):
    if not rows:return
    with Path(p).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)

def within(p,r):
    p,r=Path(p).expanduser().resolve(),Path(r).expanduser().resolve()
    return p==r or r in p.parents

def safe_output(p,protected):
    p=Path(p).expanduser().resolve()
    if any(within(p,r) for r in protected):raise ValueError('Output under protected tree: '+str(p))
    p.mkdir(parents=True,exist_ok=True);return p

def own_hashes():
    names=['polish.py','parent_lock.json','policy.json','submit_polish.sh']
    names += [str(p.relative_to(ROOT)) for folder in ('scripts','tests') for p in (ROOT/folder).glob('*') if p.is_file()]
    return {n:sha(ROOT/n) for n in sorted(names)}

def load_scan(package):
    package=Path(package).expanduser().resolve();lock=read(ROOT/'parent_lock.json')
    for rel,h in lock['scan_code'].items():checked(package/rel,h)
    sys.path.insert(0,str(package)) if str(package) not in sys.path else None
    for name in ('scan4','scan4.common','scan4.labels','scan4.collect'):
        m=importlib.import_module(name)
        if package not in Path(m.__file__).resolve().parents:raise RuntimeError('Conflicting scan4 import: '+str(m.__file__))
    common=importlib.import_module('scan4.common')
    if common.own_hashes()!=lock['scan_code']:raise ValueError('Original stage4 file set modified')
    return common

def choose_seeds(result,thresholds):
    """Return repair list only for the narrow, actually observed gradient-only case."""
    rows=result['seeds']
    if [s['seed'] for s in rows]!=[0,1,2]:raise ValueError('Need original three seeds')
    q=result['quality']
    if not all(q['checks'].get(k) is True for k in ('energy_repeatability','parameter_repeatability','state_repeatability')):
        raise ValueError('Different failure: original repeatability check did not pass')
    selected=[]
    for s in rows:
        failed=[k for k,v in s['checks'].items() if not v]
        if failed:
            if failed!=['gradient_lt_1e_5'] or not s['optimizer_success'] or s['gradient_inf']<thresholds['gradient_inf']:
                raise ValueError('Not a gradient-only stop; diagnosis required')
            selected.append(s['seed'])
        elif not s['quality_passed']:raise ValueError('Inconsistent original quality flags')
    if bool(selected)==bool(q['passed']):raise ValueError('Original point flags inconsistent')
    return selected

def parent_records(parent,lock,verify_binaries=False):
    parent=Path(parent).resolve();checked(parent/'plan.json',lock['parent_plan_sha256'])
    plan=read(parent/'plan.json');checked(parent/'preflight/status.json',lock['preflight_status_sha256'])
    if read(parent/'preflight/status.json')['status']!='PASSED':raise ValueError('Physical preflight not passed')
    if len(plan['tasks'])!=606 or [t['index'] for t in plan['tasks']]!=list(range(606)):raise ValueError('Task list changed')
    records=[];repairs=[]
    for t in plan['tasks']:
        d=parent/'runs'/('point_%04d'%t['index']);hashes=lock['points'][str(t['index'])]
        for name,h in hashes.items():checked(d/name,h)
        r=read(d/'result.json');s=read(d/'status.json');g=read(d/'gauge.json')
        if r['task']!=t or s['task']!=t or not g['passed']:raise ValueError('Task/gauge mismatch')
        selected=choose_seeds(r,plan['thresholds'])
        if selected!=lock['repair_seeds'].get(str(t['index']),[]):raise ValueError('Review set differs from audited input')
        if s['status']!=('REVIEW_REQUIRED' if selected else 'COMPLETED_LABEL'):raise ValueError('Unexpected original point state')
        checked(parent/'parameter_maps'/('m%02d.json'%t['n_spatial']),r['parameter_map_sha256'])
        if selected:
            repairs.append({'index':t['index'],'basis':t['basis'],'R_angstrom':t['R_angstrom'],'split':t['split'],
                            'seeds':selected,'parent_result_sha256':hashes['result.json']})
        if verify_binaries:
            if selected:
                checked(d/'reference_gauge.npz',r['reference']['reference_gauge_sha256'])
                for row in r['seeds']:checked(d/('seed%d'%row['seed'])/'optimized.npz',row['optimized_sha256'])
            else:checked(d/'label_theta.npy',r['label_sha256'])
        records.append((t,s,r,d,not selected))
    if len(repairs)!=11 or sum(len(r['seeds']) for r in repairs)!=11:raise ValueError('Expected 11 point/seed repairs, no broad rerun')
    return plan,records,repairs

def prepare(package,parent,out_parent):
    package,parent=Path(package).resolve(),Path(parent).resolve();common=load_scan(package)
    lock=read(ROOT/'parent_lock.json');plan,records,repairs=parent_records(parent,lock,True)
    common.locked_plan(parent)
    if within(ROOT,package) or within(ROOT,parent):raise ValueError('Extract polish package separately from protected inputs')
    out_parent=safe_output(out_parent,[ROOT,package,parent,Path(plan['backend_package']),Path(plan['reference_suite'])])
    out=Path(tempfile.mkdtemp(prefix='qcml_stage4_polish_',dir=str(out_parent)))
    for n in ('runs','logs','release'): (out/n).mkdir()
    frozen={'version':'qcml_stage4_polish_v1','created_UTC':now(),'parent_suite':str(parent),'scan_package':str(package),
            'parent_plan_sha256':lock['parent_plan_sha256'],'backend_package':plan['backend_package'],'repairs':repairs,
            'unchanged_qualified_points':595,'original_point_count':606,'original_seed_count':1818,
            'new_optimization_calls_planned':11,'policy':read(ROOT/'policy.json'),'code_sha256':own_hashes(),
            'parent_lock_sha256':sha(ROOT/'parent_lock.json'),'original_thresholds':plan['thresholds'],'original_optimizer':plan['optimizer'],
            'read_only_parent':True,'SCF_FCI_solvers_called':False,'ML_training_performed':False,'ML_final_test_evaluated':False}
    write(out/'plan.json',frozen);write(out/'status.json',{'status':'PREPARED','created_UTC':now(),'points_to_polish':11})
    print('repair_suite = '+str(out));return out

def load_frozen(suite):
    suite=Path(suite).resolve();p=read(suite/'plan.json')
    if p['code_sha256']!=own_hashes():raise ValueError('Polish code changed after preparation')
    if p['policy']!=read(ROOT/'policy.json'):raise ValueError('Polish policy changed')
    checked(ROOT/'parent_lock.json',p['parent_lock_sha256']);checked(Path(p['parent_suite'])/'plan.json',p['parent_plan_sha256'])
    common=load_scan(p['scan_package']);original=common.locked_plan(p['parent_suite'])
    if original['thresholds']!=p['original_thresholds'] or original['optimizer']!=p['original_optimizer']:raise ValueError('Original rules changed')
    return suite,p,original,common

def quality_checks(e,g,state,ham,E_FCI,T,success):
    import numpy as np
    norm=float(state@state);ss=float(ham.spin_square(state));gmax=float(abs(g).max());delta=float(e-E_FCI)
    checks={'optimizer_success':bool(success),'gradient_lt_1e_5':gmax<T['gradient_inf'],
            'norm':abs(norm-1)<T['norm_error'],'S2':abs(ss)<T['abs_S2'],
            'variational_reference':delta>=T['min_variational_gap_Eh'],'label_energy_error':delta<=T['max_label_gap_Eh'],
            'finite':bool(np.isfinite(e) and np.isfinite(g).all() and np.isfinite(state).all())}
    return checks,norm,ss,gmax,delta

def polish_seed(ansatz,ham,ci,old_row,theta,E_FCI,thresholds,policy,out):
    import numpy as np
    from scipy.optimize import minimize
    out=Path(out);out.mkdir(exist_ok=False);np.save(out/'warm_initial_theta.npy',theta,allow_pickle=False)
    calls=0;accepted=0;latest={};t0=time.perf_counter()
    with (out/'history.tsv').open('w',newline='') as f,(out/'iterations.tsv').open('w',newline='') as it:
        w=csv.writer(f,delimiter='\t');w.writerow(['evaluation','seconds','E_Eh','gradient_inf'])
        wi=csv.writer(it,delimiter='\t');wi.writerow(['iteration','evaluation','seconds','E_Eh','gradient_inf'])
        def fun(x):
            nonlocal calls,latest
            e,g=ansatz.value_grad(x);calls+=1
            if not np.isfinite(e) or not np.isfinite(g).all():raise RuntimeError('Nonfinite objective/gradient')
            latest={'E':float(e),'g':float(abs(g).max())};w.writerow([calls,time.perf_counter()-t0,e,latest['g']]);f.flush()
            return e,g
        def cb(x):
            nonlocal accepted
            accepted+=1;wi.writerow([accepted,calls,time.perf_counter()-t0,latest['E'],latest['g']]);it.flush()
            np.save(out/'latest_theta.npy',x,allow_pickle=False)
        opts={k:policy['optimizer'][k] for k in ('maxiter','ftol','gtol','maxls','maxcor')}
        opt=minimize(fun,np.asarray(theta).copy(),method='L-BFGS-B',jac=True,callback=cb,options=opts)
    e,g=ansatz.value_grad(opt.x);state=ansatz.state(opt.x)
    checks,norm,ss,gmax,delta=quality_checks(e,g,state,ham,E_FCI,thresholds,opt.success)
    fidelity=float((state@ci)**2/((state@state)*(ci@ci)))
    np.savez_compressed(out/'optimized.npz',theta=opt.x,state_ci=state)
    row={'seed':old_row['seed'],'n_parameters':ansatz.nparams,'E_total_Eh':float(e),'E_full_FCI_Eh':float(E_FCI),
         'delta_Eh':delta,'norm2':norm,'S2':ss,'gradient_inf':gmax,'fidelity_to_full_FCI':fidelity,
         'optimizer_success':bool(opt.success),'optimizer_status':int(opt.status),'optimizer_message':str(opt.message),
         'iterations':int(opt.nit),'evaluations':int(opt.nfev),'seconds':time.perf_counter()-t0,
         'checks':checks,'quality_passed':all(checks.values()),'optimized_sha256':sha(out/'optimized.npz'),
         'initial_theta_sha256':old_row['initial_theta_sha256'],'polish_initial_theta_sha256':sha(out/'warm_initial_theta.npy'),
         'gradient_quadrature':ansatz.last_quadrature,'FCI_used_as_initial_state':False,'cross_geometry_warm_start':False,
         'optimization_stage':'same_seed_parameter_polish','optimizer':policy['optimizer'],
         'old_optimizer_result':old_row,'old_iterations':old_row['iterations'],
         'total_accepted_iterations':old_row['iterations']+int(opt.nit),'old_optimization_seconds':old_row['seconds'],
         'total_optimization_seconds':old_row['seconds']+time.perf_counter()-t0,
         'L_BFGS_history_restored':False,'label_acceptance_thresholds_changed':False}
    write(out/'result.json',row);return row,np.array(opt.x),state

def run_point(suite,index,threads):
    import numpy as np
    suite,p,original,common=load_frozen(suite);parent=Path(p['parent_suite']);lock=read(ROOT/'parent_lock.json')
    match=[x for x in p['repairs'] if x['index']==index]
    if len(match)!=1:raise ValueError('Only the 11 locked review points may run')
    repair=match[0];d=parent/'runs'/('point_%04d'%index)
    for name,h in lock['points'][str(index)].items():checked(d/name,h)
    old=read(d/'result.json')
    if choose_seeds(old,original['thresholds'])!=repair['seeds']:raise ValueError('Failure type changed')
    out=suite/'runs'/d.name;out.mkdir(exist_ok=False);t0=time.perf_counter()
    status={'status':'RUNNING','index':index,'started_UTC':now(),'stage':'reference_replay','task':old['task'],
            'slurm_job_id':os.environ.get('SLURM_JOB_ID'),'hostname':__import__('platform').node(),'threads':threads}
    write(out/'status.json',status)
    try:
        common.load_backend(original['backend_package']);common.set_threads(threads)
        from qsector.sector import Sector,CompiledPool,PySCFHamiltonian
        from qsector.algebra import pool
        from qsector.ansatz import Ansatz
        from scan4.labels import label_quality,build_parameter_map
        T=original['thresholds'];n=old['task']['n_spatial']
        checked(d/'reference_gauge.npz',old['reference']['reference_gauge_sha256'])
        z=common.bounded_npz(d/'reference_gauge.npz')
        sec=Sector(n);ham=PySCFHamiltonian(sec,z['h1_mo'],z['eri_chemist'],float(z['enuc']));ci=z['full_ci_aligned'].reshape(-1)
        E=old['reference']['E_full_FCI_Eh'];hc=ham.apply(ci);norm=float(ci@ci)
        replay={'norm2':norm,'energy_Eh':float(ci@hc/norm),'residual_Eh':float(np.linalg.norm(hc-E*ci)),
                'S2':float(ham.spin_square(ci)),'FCI_solver_executed':False}
        replay['passed']=bool(abs(norm-1)<T['norm_error'] and abs(replay['energy_Eh']-E)<1e-9 and replay['residual_Eh']<T['fci_residual_Eh'] and abs(replay['S2'])<T['abs_S2'])
        write(out/'reference_replay.json',replay)
        if not replay['passed']:raise RuntimeError('Saved reference replay failed')
        ops,labels=pool(n,2,'uccsd');a=Ansatz(CompiledPool(sec,ops),ham,1)
        mp=parent/'parameter_maps'/('m%02d.json'%n);checked(mp,old['parameter_map_sha256'])
        if build_parameter_map(ops,labels)!=read(mp):raise ValueError('Parameter map changed')
        rows=[];thetas=[];states=[];pr=[];tol=p['policy']['reference_replay_tolerances']
        for old_row in old['seeds']:
            seed=old_row['seed'];q=d/('seed%d'%seed)/'optimized.npz';checked(q,old_row['optimized_sha256'])
            oz=common.bounded_npz(q);theta=oz['theta'];v=oz['state_ci']
            if theta.shape!=(a.nparams,) or v.shape!=(sec.dimension,) or not np.isfinite(theta).all() or not np.isfinite(v).all():raise ValueError('Saved vector schema')
            e,g=a.value_grad(theta);vnew=a.state(theta)
            rr={'seed':seed,'energy_difference_Eh':abs(float(e)-old_row['E_total_Eh']),
                'gradient_inf_difference':abs(float(abs(g).max())-old_row['gradient_inf']),
                'state_max_abs_difference':float(abs(v-vnew).max()),'source_optimized_sha256':sha(q)}
            rr['passed']=rr['energy_difference_Eh']<=tol['E_abs_Eh'] and rr['gradient_inf_difference']<=tol['gradient_inf_abs'] and rr['state_max_abs_difference']<=tol['state_abs']
            pr.append(rr);write(out/'parent_replays.json',pr)
            if not rr['passed']:raise RuntimeError('Original terminal state replay failed; no optimization for this seed')
            if seed in repair['seeds']:
                status['stage']='polish_seed_%d'%seed;write(out/'status.json',status)
                row,theta,v=polish_seed(a,ham,ci,old_row,theta,E,T,p['policy'],out/('seed%d'%seed))
            else:row=copy.deepcopy(old_row)
            rows.append(row);thetas.append(theta);states.append(v)
        q=label_quality(rows,thetas,states,T)
        result=copy.deepcopy(old);result.pop('label_sha256',None)
        result.update(seeds=rows,quality=q,qualified_under_locked_stage4_protocol=False,
                      qualified_under_stage4_quality_thresholds_after_polish=q['passed'],
                      original_point_result_sha256=repair['parent_result_sha256'],parent_point_directory=str(d),
                      optimization_protocol_extended=True,acceptance_thresholds_unchanged=True,
                      polish_policy=p['policy'],polished_seeds=repair['seeds'],original_status='REVIEW_REQUIRED',
                      original_point_seconds_total=old['seconds_total'],polish_point_seconds=time.perf_counter()-t0,
                      seconds_total=old['seconds_total']+time.perf_counter()-t0)
        if q['passed']:
            np.save(out/'label_theta.npy',thetas[0],allow_pickle=False);result['label_sha256']=sha(out/'label_theta.npy')
        write(out/'result.json',result)
        status.update(status='COMPLETED_POLISHED_LABEL' if q['passed'] else 'REVIEW_REQUIRED',stage='complete',
                      quality_passed=q['passed'],optimization_protocol_extended=True)
        print('point',index,'status',status['status'],flush=True)
    except Exception as exc:
        status.update(status='FAILED',error=repr(exc),traceback=traceback.format_exc());raise
    finally:
        status['finished_UTC']=now();write(out/'status.json',status)
    return q['passed']

def effective_records(suite,p,original):
    """Only validated replacements in the new suite; never mutate old 606 directories."""
    import numpy as np
    parent=Path(p['parent_suite']);lock=read(ROOT/'parent_lock.json');_,records,_=parent_records(parent,lock,False)
    out=[];summ=[];overrides=[]
    for t,s,r,d,valid in records:
        idx=t['index'];source='unchanged_parent';problem=''
        if idx in [x['index'] for x in p['repairs']]:
            source='polish_overlay';d=suite/'runs'/d.name
            try:
                s=read(d/'status.json');r=read(d/'result.json')
                if r['task']!=t or r['original_point_result_sha256']!=lock['points'][str(idx)]['result.json']:raise ValueError('Overlay provenance mismatch')
                if r['polish_policy']!=p['policy'] or not r['acceptance_thresholds_unchanged']:raise ValueError('Overlay policy mismatch')
                valid=s['status']=='COMPLETED_POLISHED_LABEL' and r['quality']['passed'] is True and r['qualified_under_stage4_quality_thresholds_after_polish'] is True
                if valid:
                    if not all(x['quality_passed'] and all(x['checks'].values()) for x in r['seeds']):raise ValueError('Bad seed quality in release')
                    if not all(r['quality']['checks'].values()) or r['quality']['selected_seed']!=0:raise ValueError('Bad three-start check')
            except (OSError,ValueError,KeyError) as exc:
                valid=False;problem=repr(exc);s={'status':'MISSING_OR_INVALID_OVERLAY'};r=None
        try:
            if valid:
                checked(d/'label_theta.npy',r['label_sha256']);theta=np.load(d/'label_theta.npy',allow_pickle=False)
                if theta.shape!=(t['n_parameters'],) or not np.isfinite(theta).all():raise ValueError('Bad selected theta')
                checked(parent/'parameter_maps'/('m%02d.json'%t['n_spatial']),r['parameter_map_sha256'])
        except (OSError,ValueError,KeyError) as exc:valid=False;problem=repr(exc)
        out.append((t,s,r,d,valid))
        summ.append({'index':idx,'basis':t['basis'],'R_angstrom':t['R_angstrom'],'split':t['split'],'source':source,
                     'status':s['status'],'label_verified':valid,'problem':problem,'source_directory':str(d)})
    return out,summ

def release_dataset(suite,p,original,records):
    from scan4.collect import export_dataset
    release=suite/'release'
    source=Path(p['parent_suite'])
    # A read-only logical view for upstream exporter; original plan bytes are preserved.
    for rel in ['plan.json','transfer_protocol.json','parameter_map_hashes.json']+[str(x.relative_to(source)) for x in (source/'parameter_maps').glob('*.json')]:
        target=release/rel;target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():checked(target,sha(source/rel))
        else:shutil.copyfile(source/rel,target)
    result=export_dataset(release,original,records)
    if result['status']=='READY_FOR_LABEL_REVIEW':
        mf=Path(result['path'])/'manifest.json';m=read(mf)
        m.update(optimization_protocol_extended=True,
                 extended_polish_plan_sha256=sha(suite/'plan.json'),original_parent_suite=str(source),
                 repair_policy=p['policy'],repaired_point_indices=[x['index'] for x in p['repairs']],
                 label_acceptance_thresholds_unchanged=True,labels_keep_original_seed0_lineage=True,
                 original_optimization_history_is_not_an_uninterrupted_run=True,
                 release_status_detail='READY_FOR_LABEL_REVIEW_AFTER_TARGETED_GRADIENT_POLISH',
                 optimizer_cost_note='595 original points reused; 11 seeds continued; initial and polishing costs separately recorded.',
                 physical_label_qc_not_ML_test_evaluation=True)
        write(mf,m)
    return result

def publish_archive(out,cap=ARCHIVE_CAP):
    out=Path(out);partial=Path(str(out)+'.tar.gz.partial');final=Path(str(out)+'.tar.gz')
    if partial.exists() or final.exists():raise ValueError('Archive already exists')
    with tarfile.open(partial,'w:gz',compresslevel=6) as tf:
        for f in sorted(out.rglob('*')):
            if f.is_file() and not f.is_symlink():tf.add(f,arcname=out.name+'/'+str(f.relative_to(out)),recursive=False)
    if partial.stat().st_size>cap:
        partial.unlink();raise RuntimeError('Archive hard limit exceeded; formal tar NOT published')
    partial.rename(final);return final

def collect(suite):
    suite,p,original,common=load_frozen(suite)
    records,summary=effective_records(suite,p,original)
    complete=len(records)==606 and all(x[-1] for x in records)
    release={'status':'NOT_RELEASED_INCOMPLETE_OR_UNQUALIFIED','path':None}
    if complete:
        try:release=release_dataset(suite,p,original,records)
        except Exception as exc:release={'status':'EXPORT_FAILED','error':repr(exc),'path':None}
    out=Path(tempfile.mkdtemp(prefix='qcml_stage4_polish_audit_',dir=str(suite.parent)))
    table(out/'effective_points.tsv',summary)
    cs={'status':'COMPLETE_POLISH_AND_RELEASE' if complete and release['status']=='READY_FOR_LABEL_REVIEW' else 'INCOMPLETE_OR_REVIEW_REQUIRED',
        'parent_preserved':True,'effective_qualified_points':sum(x[-1] for x in records),'planned_points':606,
        'original_qualified_points_reused':595,'planned_polished_seed_count':11,'dataset':release,
        'optimization_protocol_extended':True,'acceptance_thresholds_changed':False,'ML_training_performed':False,'ML_final_test_evaluated':False}
    write(out/'collection_status.json',cs)
    suite_status=read(suite/'status.json') if (suite/'status.json').is_file() else {}
    suite_status.update(status=('COMPLETED' if cs['status']=='COMPLETE_POLISH_AND_RELEASE' else 'REVIEW_REQUIRED'),
                        collection_status=cs['status'],dataset=release,updated_UTC=now())
    write(suite/'status.json',suite_status)
    candidates=[(suite/'plan.json','polish_plan.json'),(suite/'status.json','status.json'),(suite/'submission.json','submission.json'),
                (Path(p['parent_suite'])/'plan.json','original_plan.json')]
    for f in (suite/'runs').rglob('*'):
        if f.is_file() and f.suffix in ('.json','.tsv'):candidates.append((f,'polished/'+str(f.relative_to(suite/'runs'))))
    for f in sorted((suite/'logs').glob('*')):
        if f.is_file() and f.suffix in ('.log','.err','.txt'):candidates.append((f,'logs/'+f.name))
    # Compact original records support re-audit of all 606 logical labels, no binary arrays.
    for t,s,r,d,v in records:
        if v and r is not None:
            candidates.append((d/'result.json','effective_records/point_%04d.json'%t['index']))
    if release.get('path'):
        for f in Path(release['path']).rglob('*'):
            if f.is_file() and f.suffix in ('.json','.tsv'):candidates.append((f,'dataset_metadata/'+str(f.relative_to(release['path']))))
    candidates += [(ROOT/rel,'source/'+rel) for rel in own_hashes()]
    used=sum(f.stat().st_size for f in out.iterdir() if f.is_file());manifest=[]
    for src,rel in candidates:
        entry={'source':str(src),'archive_relative_path':rel}
        if not src.is_file() or src.is_symlink():entry['status']='MISSING'
        elif src.stat().st_size>2*1024**2:entry['status']='SKIPPED_FILE_CAP'
        elif used+src.stat().st_size>CONTENT_CAP:entry['status']='SKIPPED_CONTENT_CAP'
        else:
            target=out/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,target);used+=target.stat().st_size
            entry.update(status='INCLUDED',bytes=target.stat().st_size,sha256=sha(target))
        manifest.append(entry)
    write(out/'collection_manifest.json',manifest)
    archive=publish_archive(out)
    print('audit_tarball = '+str(archive));print('audit_KiB = %.3f'%(archive.stat().st_size/1024));print('collection_status = '+cs['status']);print('dataset = '+str(release.get('path')))
    return cs,archive

def run_all(suite,threads):
    suite,p,original,common=load_frozen(suite)
    state={'status':'RUNNING','started_UTC':now(),'records':[],'ML_training_performed':False,'ML_final_test_evaluated':False}
    try:
        for item in p['repairs']:
            idx=item['index'];log=suite/'logs'/('point_%04d.log'%idx)
            if (suite/'runs'/('point_%04d'%idx)).exists():
                state['records'].append({'index':idx,'status':'EXISTING_PRESERVED','returncode':None});continue
            argv=[sys.executable,str(ROOT/'polish.py'),'run-point','--suite',str(suite),'--index',str(idx),'--threads',str(threads)]
            with log.open('w') as f:proc=subprocess.run(argv,stdout=f,stderr=subprocess.STDOUT)
            state['records'].append({'index':idx,'returncode':proc.returncode,'log':str(log)})
            write(suite/'status.json',state)
        state['status']='OPTIMIZATION_CALLS_FINISHED'
    except BaseException as exc:
        state.update(status='INTERRUPTED_OR_FAILED',error=repr(exc),traceback=traceback.format_exc());raise
    finally:
        state['finished_UTC']=now();write(suite/'status.json',state)
    cs,archive=collect(suite)
    state['status']='COMPLETED' if cs['status']=='COMPLETE_POLISH_AND_RELEASE' else 'REVIEW_REQUIRED'
    state['archive']=str(archive);write(suite/'status.json',state)
    return 0 if state['status']=='COMPLETED' else 3

def submit(suite,partition,limit,reserve,threads,walltime,account=None):
    suite,p,original,common=load_frozen(suite)
    if (suite/'submission.json').exists():raise ValueError('Submission already attempted; inspect recorded IDs instead of repeating')
    if not 1<=threads<=16 or limit<1 or reserve<0:raise ValueError('Invalid resource budget')
    q=subprocess.run(['squeue','--array','--noheader','--user',getpass.getuser(),'--format=%i|%j|%T'],text=True,capture_output=True,check=True)
    entries=[line.strip().split('|') for line in q.stdout.splitlines() if line.strip()]
    if any(len(x)!=3 or re.fullmatch(r'\d+(?:_\d+)?',x[0]) is None for x in entries):raise ValueError('Unexpected expanded queue output')
    if len(entries)+1+reserve>limit:raise RuntimeError('No available submission slot under assumed limit; wait, cancel nothing')
    # One ordinary job, not 606 or 11 array entries. Avoid duplicate concurrent polish for this parent.
    if any(x[1]=='qcml-s4-polish' for x in entries):raise RuntimeError('An active polish job exists; inspect before another submission')
    meta={'status':'SUBMITTING','queue_count':len(entries),'assumed_submit_limit':limit,'reserve':reserve,'new_jobs':1,'created_UTC':now()}
    write(suite/'submission.json',meta)
    env=dict(os.environ)
    for k in list(env):
        if k.startswith('SBATCH_'):del env[k]
    env.update(QCML_POLISH_SUITE=str(suite),QCML_POLISH_PACKAGE=str(ROOT),QCML_PYTHON=sys.executable,QCML_THREADS=str(threads),PYTHONDONTWRITEBYTECODE='1')
    args=['sbatch','--parsable','--export=ALL','--partition='+partition,'--cpus-per-task='+str(threads),'--time='+walltime,
          '--output='+str(suite/'logs/slurm-%j.log'),'--error='+str(suite/'logs/slurm-%j.err')]
    if account:args.append('--account='+account)
    args.append(str(ROOT/'scripts/run_polish.slurm'));meta['command']=args
    try:
        proc=subprocess.run(args,text=True,capture_output=True,env=env,timeout=60)
        meta.update(returncode=proc.returncode,stdout=proc.stdout,stderr=proc.stderr)
        if proc.returncode:
            meta['status']='REJECTED';raise RuntimeError('Slurm rejected submission: '+proc.stderr)
        if re.fullmatch(r'\d+(?:;[A-Za-z0-9_.-]+)?',proc.stdout.strip()) is None:
            meta['status']='ACCEPTANCE_UNKNOWN';raise RuntimeError('Unknown sbatch response; inspect queue, do not blindly retry')
        meta['status']='ACCEPTED';meta['job_id']=proc.stdout.strip().split(';')[0]
    except subprocess.TimeoutExpired:
        meta['status']='ACCEPTANCE_UNKNOWN';raise
    finally:write(suite/'submission.json',meta)
    print('polish_job = '+meta['job_id']);print('Only 1 job; 11 saved seed endpoints will be processed sequentially.')

def main():
    ap=argparse.ArgumentParser(description=__doc__);sub=ap.add_subparsers(dest='cmd',required=True)
    p=sub.add_parser('prepare');p.add_argument('--scan-package',required=True);p.add_argument('--parent-suite',required=True);p.add_argument('--out-parent',required=True)
    for cmd in ('run','run-point','collect','submit'):
        p=sub.add_parser(cmd);p.add_argument('--suite',required=True)
        if cmd in ('run','run-point','submit'):p.add_argument('--threads',type=int,default=1)
        if cmd=='run-point':p.add_argument('--index',type=int,required=True)
        if cmd=='submit':
            p.add_argument('--partition',default='intel');p.add_argument('--limit',type=int,default=40);p.add_argument('--reserve',type=int,default=2);p.add_argument('--time',default='04:00:00');p.add_argument('--account')
    a=ap.parse_args()
    if a.cmd=='prepare':prepare(a.scan_package,a.parent_suite,a.out_parent);return 0
    if a.cmd=='run':return run_all(a.suite,a.threads)
    if a.cmd=='run-point':return 0 if run_point(a.suite,a.index,a.threads) else 3
    if a.cmd=='collect':collect(a.suite);return 0
    if a.cmd=='submit':submit(a.suite,a.partition,a.limit,a.reserve,a.threads,a.time,a.account);return 0

if __name__=='__main__':sys.exit(main())
