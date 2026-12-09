#!/usr/bin/env python3
"""Fine-tune from original joint17 inputs and embeddings; reuse VQE labels."""
import argparse
import contextlib
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import traceback
import zipfile

for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
import numpy as np
from ft.io import checked,object_hash,read_json,read_weights,require,sha256,write_json
from ft.data import metadata,train_val,load_split,parameter_metrics,check_prepared_manifest
from ft.model import FeatureTransformer,predict
from descriptors import source_schema,descriptor_pool

ROOT=Path(__file__).resolve().parent
DEFAULT_TRANS=Path('/online1/huangdq_group/liujie/taoyx/trans')


def identity():
    p=ROOT/'package_files.json'
    for name,h in read_json(p).items():checked(ROOT/name,h)
    return sha256(p)


def source_entries(trans):
    source=read_json(ROOT/'source17.json');entries=[]
    for item in source['seeds']:
        p=Path(trans)/Path(item['default_directory']).relative_to(DEFAULT_TRANS)/'best.pt'
        checked(p,item['weights_sha256'])
        model=FeatureTransformer(14,303,**source['architecture'])
        model.load_state_dict(read_weights(p),strict=True)
        entries.append({'seed':item['seed'],'checkpoint':str(p),'weights_sha256':item['weights_sha256']})
    return source,entries


def dataset_paths(tasks,h6=None):
    require(bool(tasks) and len(set(tasks))==len(tasks),'Select each target task only once')
    known={'lih_631gstar':ROOT/'inputs/lih_631gstar','n2':ROOT/'inputs/n2'}
    if h6 is not None:known['h6']=Path(h6).expanduser().resolve()
    out={}
    for task in tasks:
        require(task in known,'H6 data required: prepare a full-amplitude H6 table using import_h6.py --help')
        out[task]=str(known[task].resolve())
    return out


def preflight(tasks=('lih_631gstar','n2'),trans=DEFAULT_TRANS,h6=None,data_only=False):
    package_hash=identity();source_schema();paths=dataset_paths(tasks,h6)
    for task,path in paths.items():
        root,m=metadata(task,path)
        for name,h in m['files_sha256'].items():checked(root/name,h)
        # Test amplitudes remain unopened: only train/validation arrays are loaded here.
        blocks=train_val(task,path)
        require(not(set(m['split_indices']['train'])&set(m['split_indices']['test'])),'Test/train overlap')
        require(not(set(m['split_indices']['val'])&set(m['split_indices']['test'])),'Test/validation overlap')
        if task in ('lih_631gstar','n2'):
            require(all(str(i) in m['references'] for i in m['split_indices']['test']),
                    'All matched test Hamiltonians are required')
        print('DATA_VERIFIED task=%s counts=%s input_dim=%d output_dim=%d original_scaler=True'%
              (task,m['counts'],m['input_dim'],m['n_parameters']),flush=True)
    if not data_only:
        source_entries(trans);print('PRETRAINED_JOINT17_CHECKPOINTS_VERIFIED=3',flush=True)
    print('DATA_PREFLIGHT_PASS' if data_only else 'PREFLIGHT_PASS',flush=True)
    return package_hash,paths


def prepare(tasks=('lih_631gstar','n2'),trans=DEFAULT_TRANS,h6=None,out_root=None):
    from ft.train import DEFAULT_TRAINING
    package_hash,paths=preflight(tasks,trans,h6);source,entries=source_entries(trans)
    stamp=dt.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    root=Path(out_root).expanduser().resolve() if out_root else Path(trans)/'revision_runs'/('qcml_original_inputs_ft_'+stamp)
    require(root!=ROOT and ROOT not in root.parents,'Output must be outside the package')
    root.mkdir(parents=True,exist_ok=False);(root/'logs').mkdir()
    snapshots={}
    for task,path in paths.items():
        dest=root/'input_snapshot'/task
        shutil.copytree(path,dest);snapshots[task]=str(dest)
    paths=snapshots
    plan={'root':str(root),'trans':str(Path(trans).resolve()),'package_manifest_sha256':package_hash,
          'tasks':list(tasks),'datasets':paths,'dataset_identity':{
              task:{'manifest_sha256':sha256(Path(path)/'manifest.json')} for task,path in paths.items()},
          'architecture':source['architecture'],'training':dict(DEFAULT_TRAINING),
          'entries':[{'task':task,'seed':item['seed'],'source':{
              'checkpoint':item['checkpoint'],'weights_sha256':item['weights_sha256']}}
              for task in tasks for item in entries],
          'source_input_dim':14,'source_input_embeddings_retained':True,'source_scaler_retained':True,
          'source_categories_retained_in_order':source_schema()['systems'],
          'new_categories_appended':['N2','H6'],'test_used_for_checkpoint_selection':False,
          'VQE_label_generation_performed':False,'prediction_VQE_steps':0}
    plan['plan_sha256']=object_hash(plan);write_json(root/'plan.json',plan)
    (ROOT/'active_run.txt').write_text(str(root)+'\n')
    print('OUT_ROOT='+str(root),flush=True)
    return root


def load_plan(root):
    root=Path(root).expanduser().resolve();plan=read_json(root/'plan.json')
    require(plan['root']==str(root),'Run directory moved')
    require(plan['package_manifest_sha256']==identity(),'Package changed after preparation')
    require(object_hash({k:v for k,v in plan.items() if k!='plan_sha256'})==plan['plan_sha256'],'Plan changed')
    for task in plan['tasks']:check_prepared_manifest(plan,task)
    return root,plan


def operators(root,m):
    from vendor.qsector.sector import CompiledPool,Sector
    ops,labels=descriptor_pool(m['n_spatial'],m['n_electrons']//2,m['family'])
    require(len(ops)*m['layers']==m['n_parameters'],'Output parameter/generator mismatch')
    if (Path(root)/'parameter_map.json').exists():
        expected=read_json(Path(root)/'parameter_map.json')
        if isinstance(expected,list):
            actual=[{'parameter_index':i,'layer':0,'base_index':i,'label':label,
                     'terms':[{'word':[list(q) for q in word],'coefficient':float(c)}
                              for word,c in sorted(op.terms.items())]}
                    for i,(op,label) in enumerate(zip(ops,labels))]
            require(expected==actual,'LiH generator ordering changed')
        else:
            actual=[{'index':i,'label':label,'terms':[{'word':[list(q) for q in word],'coefficient':float(c)}
                     for word,c in sorted(op.terms.items())]} for i,(op,label) in enumerate(zip(ops,labels))]
            require(expected['base_generators']==actual,'Target generator ordering changed')
    return CompiledPool(Sector(m['n_spatial'],m['n_electrons']//2,m['n_electrons']//2),ops)


def evaluate(plan,entry,folder):
    from pyscf import lib
    from vendor.qsector.ansatz import Ansatz
    from vendor.qsector.sector import PySCFHamiltonian
    import csv,time
    lib.num_threads(1);folder=Path(folder);task=entry['task']
    root,m=metadata(task,plan['datasets'][task]);check_prepared_manifest(plan,task)
    best=read_json(folder/'best_meta.json');checked(folder/'best.pt',best['weights_sha256'])
    require(best['selection_split']=='val' and not best['test_labels_opened'] and best['after_unfreezing'],
            'Checkpoint selection protocol changed')
    test=load_split(task,root,'test',allow_test=True)
    model=FeatureTransformer(m['input_dim'],m['n_parameters'],**plan['architecture'])
    model.load_state_dict(read_weights(folder/'best.pt'),strict=True)
    start=time.perf_counter();prediction=predict(model,test['x']);forward_seconds=time.perf_counter()-start
    np.savez_compressed(folder/'test_predictions.npz',index=test['index'],R_angstrom=test['raw'][:,0],
                        theta_pred=prediction,theta_VQE=test['y'],sample_id=test['sample_id'])
    metric=parameter_metrics(prediction,test['y']);records=[]
    physical=all(str(int(i)) in m['references'] for i in test['index'])
    if physical:
        compiled=operators(root,m)
        for j,index in enumerate(test['index']):
            lock=m['references'][str(int(index))];checked(root/lock['path'],lock['sha256'])
            require(lock['split']=='test' and lock['R_angstrom']==float(test['raw'][j,0]),'Reference geometry/split mismatch')
            with np.load(root/lock['path'],allow_pickle=False) as z:
                h=PySCFHamiltonian(compiled.sector,z[lock['h1_key']],z[lock['eri_key']],float(z[lock['constant_key']]))
            ansatz=Ansatz(compiled,h,m['layers']);vqe=ansatz.state(test['y'][j]);state=ansatz.state(prediction[j])
            ev=float(vqe@h.apply(vqe)/(vqe@vqe));ep=float(state@h.apply(state)/(state@state))
            require(abs(ev-lock['E_VQE_Eh'])<1e-8,'Matched VQE energy replay failed')
            records.append({'task':task,'seed':entry['seed'],'index':int(index),'R_angstrom':float(test['raw'][j,0]),
                'E_VQE_Eh':ev,'E_QCML_Eh':ep,'energy_error_mHa':1000*(ep-ev),
                'absolute_energy_error_mHa':1000*abs(ep-ev),
                'fidelity_to_VQE':float((state@vqe)**2/((state@state)*(vqe@vqe))),
                'parameter_RMSE':float(np.sqrt(np.mean((prediction[j]-test['y'][j])**2))),
                'prediction_VQE_steps':0})
            print('TEST task=%s seed=%d R=%.5f abs_dE_mHa=%.8g'%(task,entry['seed'],test['raw'][j,0],records[-1]['absolute_energy_error_mHa']),flush=True)
        with (folder/'test_results.tsv').open('w',encoding='utf-8',newline='') as stream:
            w=csv.DictWriter(stream,fieldnames=list(records[0]),delimiter='\t');w.writeheader();w.writerows(records)
        errors=np.array([r['energy_error_mHa'] for r in records])
        metric.update(energy_RMSE_mHa=float(np.sqrt(np.mean(errors**2))),
                      energy_max_abs_mHa=float(np.max(abs(errors))),
                      minimum_fidelity_to_VQE=min(r['fidelity_to_VQE'] for r in records),
                      test_results_sha256=sha256(folder/'test_results.tsv'))
    metric.update(evaluation_scope='parameters_energy_fidelity' if physical else 'parameters_only_no_matched_Hamiltonians',
                  all_test_geometries_retained=True,test_used_for_checkpoint_selection=False,
                  prediction_VQE_steps=0,forward_pass_seconds=forward_seconds,
                  best_weights_sha256=best['weights_sha256'],
                  test_predictions_sha256=sha256(folder/'test_predictions.npz'))
    write_json(folder/'test_metrics.json',metric);return metric


def worker(root,index):
    from ft.train import train_one
    root,plan=load_plan(root);require(0<=index<len(plan['entries']),'Invalid task/seed index')
    entry=plan['entries'][index];folder=root/entry['task']/('seed%d'%entry['seed'])
    if folder.exists():
        status=read_json(folder/'status.json') if (folder/'status.json').exists() else {'status':'INTERRUPTED_BEFORE_STATUS'}
        if status['status']=='COMPLETED':return 0
        if status['status'] in ['EVALUATION_FAILED','TRAINED_VALIDATION_SELECTED']:
            require(read_json(folder/'config.json')['plan_sha256']==plan['plan_sha256'],'Previous selected checkpoint plan differs')
            from ft.train import seed_all
            seed_all(900000+entry['seed'],1)
        else:
            backup=root/'interrupted'/entry['task']/('seed%d_%s'%(entry['seed'],dt.datetime.now().strftime('%Y%m%d_%H%M%S_%f')))
            backup.parent.mkdir(parents=True,exist_ok=True);os.replace(str(folder),str(backup))
            print('RESTART_INTERRUPTED_FIT; previous files retained: '+str(backup),flush=True)
            status=train_one(plan,entry,folder,threads=1)
    else:status=train_one(plan,entry,folder,threads=1)
    try:
        result=evaluate(plan,entry,folder)
        status.update(status='COMPLETED',test=result,test_labels_opened=True,
                      test_opened_only_after_checkpoint_selection=True)
        write_json(folder/'status.json',status)
    except BaseException as exc:
        status.update(status='EVALUATION_FAILED',error=repr(exc),traceback=traceback.format_exc())
        write_json(folder/'status.json',status);raise
    return 0


def pack(root):
    root=Path(root).resolve();dest=root.parent/(root.name+'_results.zip');temp=dest.with_suffix('.zip.partial')
    hashes={}
    with zipfile.ZipFile(temp,'w') as z:
        for path in sorted(root.rglob('*')):
            if not path.is_file() or path.is_symlink() or path.name.endswith('.tmp'):continue
            if path.suffix not in ['.json','.tsv','.pt','.npz','.npy','.log','.out','.err']:continue
            data=path.read_bytes();name=str(path.relative_to(root));hashes[name]=__import__('hashlib').sha256(data).hexdigest()
            z.writestr(name,data,compress_type=zipfile.ZIP_STORED if path.suffix=='.npz' else zipfile.ZIP_DEFLATED)
        z.writestr('archive_sha256.json',json.dumps(hashes,indent=2),compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(temp) as z:
        require(z.testzip() is None,'Archive CRC failed')
        for name,h in hashes.items():
            require(__import__('hashlib').sha256(z.read(name)).hexdigest()==h,'Archive hash mismatch: '+name)
    os.replace(str(temp),str(dest));print('RESULT_ARCHIVE='+str(dest),flush=True);return dest


def collect(root):
    root,plan=load_plan(root);results=[];missing=[]
    for entry in plan['entries']:
        folder=root/entry['task']/('seed%d'%entry['seed'])
        try:
            status=read_json(folder/'status.json');require(status['status']=='COMPLETED','Run incomplete')
            metrics=read_json(folder/'test_metrics.json');init=read_json(folder/'initialization.json')
            config=read_json(folder/'config.json');require(config['plan_sha256']==plan['plan_sha256'],'Seed plan differs')
            require(config['source']==entry['source'],'Seed source checkpoint differs')
            require(status['source_checkpoint_sha256']==entry['source']['weights_sha256'],'Source provenance differs')
            require(init['original_input_embeddings_copied_exactly'],'Original input embeddings not retained')
            checked(folder/'best.pt',metrics['best_weights_sha256'])
            checked(folder/'test_predictions.npz',metrics['test_predictions_sha256'])
            if 'test_results_sha256' in metrics:checked(folder/'test_results.tsv',metrics['test_results_sha256'])
            results.append({'task':entry['task'],'seed':entry['seed'],**metrics,
                            'best_epoch':status['best_epoch'],'epochs_completed':status['epochs_completed'],
                            'training_seconds':status['training_seconds_including_validation']})
        except (OSError,ValueError,KeyError) as exc:missing.append({'task':entry['task'],'seed':entry['seed'],'error':repr(exc)})
    report={'status':'COMPLETE' if not missing else 'INCOMPLETE','seeds':results,'missing':missing,
            'original_source_input_schema_retained':True,'original_source_scaler_retained':True,
            'original_input_embeddings_copied':True,'previous_six_feature_predictions_reused':False}
    write_json(root/'summary.json',report);print('STATUS='+report['status'],flush=True);pack(root)
    return 0 if not missing else 2


def direct(root):
    root,plan=load_plan(root)
    with (root/'direct.lock').open('a+') as lock:
        try:fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise ValueError('This run already has an active direct driver')
        record={'status':'RUNNING','pid':os.getpid(),'plan_sha256':plan['plan_sha256']}
        write_json(root/'direct_status.json',record)
        try:
            for i,entry in enumerate(plan['entries']):
                log=root/'logs'/('%s_seed%d.log'%(entry['task'],entry['seed']))
                command=[sys.executable,'-u','-B',str(ROOT/'qcml14.py'),'worker','--root',str(root),'--index',str(i)]
                print('RUNNING task=%s seed=%d log=%s'%(entry['task'],entry['seed'],log),flush=True)
                with log.open('a',encoding='utf-8') as stream:
                    child=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,
                                           start_new_session=True,pass_fds=(lock.fileno(),))
                    record.update(task=entry['task'],seed=entry['seed'],child_pid=child.pid)
                    write_json(root/'direct_status.json',record)
                    try:code=child.wait()
                    finally:
                        if child.poll() is None:
                            try:os.killpg(child.pid,signal.SIGTERM)
                            except ProcessLookupError:pass
                            try:child.wait(timeout=10)
                            except subprocess.TimeoutExpired:
                                try:os.killpg(child.pid,signal.SIGKILL)
                                except ProcessLookupError:pass
                                child.wait()
                if code:print('WORKER_FAILED: '+str(log),flush=True)
            code=collect(root);record['status']='COMPLETE' if code==0 else 'INCOMPLETE'
            write_json(root/'direct_status.json',record);pack(root);return code
        except BaseException as exc:
            record.update(status='INTERRUPTED',error=repr(exc));write_json(root/'direct_status.json',record);raise


def main():
    def interrupted(signum,frame):raise KeyboardInterrupt('Signal %d'%signum)
    signal.signal(signal.SIGTERM,interrupted)
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='cmd',required=True)
    for cmd in ['preflight','start']:
        q=sub.add_parser(cmd);q.add_argument('--tasks',nargs='+',choices=['lih_631gstar','n2','h6'],default=['lih_631gstar','n2'])
        q.add_argument('--trans',type=Path,default=DEFAULT_TRANS);q.add_argument('--h6',type=Path)
        if cmd=='preflight':q.add_argument('--data-only',action='store_true')
        else:q.add_argument('--out-root',type=Path)
    for cmd in ['resume','collect','pack','status','worker']:
        q=sub.add_parser(cmd);q.add_argument('--root',type=Path)
        if cmd=='worker':q.add_argument('--index',type=int,required=True)
    a=p.parse_args()
    if a.cmd=='preflight':preflight(a.tasks,a.trans,a.h6,a.data_only);return 0
    if a.cmd=='start':return direct(prepare(a.tasks,a.trans,a.h6,a.out_root))
    root=a.root if a.root is not None else Path((ROOT/'active_run.txt').read_text().strip())
    if a.cmd=='worker':return worker(root,a.index)
    if a.cmd=='resume':return direct(root)
    if a.cmd=='collect':return collect(root)
    if a.cmd=='pack':pack(root);return 0
    root,plan=load_plan(root);print('OUT_ROOT='+str(root))
    for entry in plan['entries']:
        f=root/entry['task']/('seed%d'%entry['seed'])/'status.json'
        print(entry['task'],'seed='+str(entry['seed']),read_json(f)['status'] if f.exists() else 'NOT_STARTED')
    return 0


if __name__=='__main__':sys.exit(main())
