#!/usr/bin/env python3
"""Sealed validation-selected scratch controls and matched FCI/VQE evaluation."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
import traceback

for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
import numpy as np


BASE=Path(__file__).resolve().parent
CODE=BASE/'source/QCML_Joint17_OriginalInputs_Finetune_v1'
FINE=BASE/'finetune'
OUT=BASE/'comparison'
sys.path.insert(0,str(CODE))
from ft.io import checked,object_hash,read_json,read_weights,require,runtime,save_weights,sha256,write_json
from ft.data import train_val,load_split,metadata,parameter_metrics
from ft.model import FeatureTransformer,is_backbone,tensor_hash,set_stage,predict,batch_check
from ft.train import seed_all,epoch_order


def table(path,rows):
    rows=list(rows);require(bool(rows),'No rows to export')
    with Path(path).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def protocol():
    p=OUT/'protocol.json';value=read_json(p)
    require(object_hash({k:v for k,v in value.items() if k!='protocol_sha256'})==value['protocol_sha256'],'Protocol changed')
    for name,h in value['program_files_sha256'].items():checked(BASE/name,h)
    source=read_json(FINE/'plan.json');checked(CODE/'package_files.json',source['package_manifest_sha256'])
    for task in value['tasks']:
        root=FINE/'input_snapshot'/task;m=read_json(root/'manifest.json')
        checked(root/'manifest.json',value['datasets'][task]['manifest_sha256'])
        for name,h in m['files_sha256'].items():checked(root/name,h)
    return value


def prepare():
    require(not (OUT/'protocol.json').exists(),'A sealed protocol already exists')
    OUT.mkdir(parents=True,exist_ok=True)
    source=read_json(FINE/'plan.json')
    for name,h in read_json(CODE/'package_files.json').items():checked(CODE/name,h)
    cfg=dict(source['training'])
    standard=dict(cfg,warmup_epochs=0,backbone_lr=.001,interface_lr=.001)
    value={'tasks':['lih_631gstar','n2'],'seeds':[0,1,2],
        'architecture':source['architecture'],'datasets':{},
        'controls':{'scratch_matched':{'training':cfg,'description':'Random initialization; same optimizer groups, learning rates, 50-epoch head warm-up and selection protocol as fine-tuning'},
                    'scratch_all_layers':{'training':standard,'description':'Random initialization; all parameters trained from epoch 1 with learning rate 0.001; same remaining optimizer, validation and stopping rules'}},
        'fine_tuning_source':'original 17-task jointly pretrained Transformer, as pinned in the received run',
        'head_initialization':'same seed 230000+s; weight std=0.001; bias from target training means',
        'selection':'minimum validation parameter MSE; no test or FCI selection',
        'all_zero_amplitudes_retained':True,'prediction_VQE_optimization_steps':0,
        'FCI_reference':'full-orbital FCI for LiH; exact active-space FCI (CASCI) for N2',
        'FCI_Hamiltonians':'same saved integrals and orbital ordering as VQE and QCML',
        'program_files_sha256':{Path(__file__).name:sha256(__file__)}}
    for task in value['tasks']:
        root=FINE/'input_snapshot'/task;m=read_json(root/'manifest.json');train_val(task,root)
        value['datasets'][task]={'manifest_sha256':sha256(root/'manifest.json'),'counts':m['counts'],
            'input_dim':m['input_dim'],'output_dim':m['n_parameters']}
    value['protocol_sha256']=object_hash(value);write_json(OUT/'protocol.json',value)
    print('PROTOCOL_SEALED',value['protocol_sha256'],flush=True)


def random_model(task,seed,data,p):
    import torch
    seed_all(900000+seed,1);torch.manual_seed(230000+seed)
    model=FeatureTransformer(data['train']['x'].shape[1],data['train']['y'].shape[1],**p['architecture'])
    with torch.no_grad():
        torch.nn.init.normal_(model.head.weight,std=.001)
        model.head.bias.copy_(torch.as_tensor(data['train']['y'].mean(axis=0),dtype=torch.float32))
    copied=[k for k in model.state_dict() if is_backbone(k)]
    initial_hash=tensor_hash(model.state_dict(),copied)
    fine=read_json(FINE/task/('seed%d'%seed)/'initialization.json')
    audit={'method':'random_initialization','pretrained_parameters_loaded':0,'seed':seed,
        'torch_target_seed':230000+seed,'input_dim':model.input_dim,'output_dim':model.head.out_features,
        'initial_backbone_tensor_sha256':initial_hash,
        'paired_finetune_random_before_transfer_sha256':fine['random_backbone_before_transfer_sha256'],
        'random_initial_backbone_matches_finetune_pretransfer':initial_hash==fine['random_backbone_before_transfer_sha256'],
        'head_bias_from_training_only':True,'test_labels_opened':False}
    return model,audit


def train_case(method,task,seed):
    import torch
    p=protocol();cfg=p['controls'][method]['training'];folder=OUT/method/task/('seed%d'%seed)
    if (folder/'status.json').exists() and read_json(folder/'status.json')['status']=='TRAINED':return
    folder.mkdir(parents=True,exist_ok=False)
    status={'status':'TRAINING','method':method,'task':task,'seed':seed,'protocol_sha256':p['protocol_sha256'],'test_labels_opened':False}
    write_json(folder/'status.json',status)
    try:
        data=train_val(task,FINE/'input_snapshot'/task)
        model,init=random_model(task,seed,data,p);write_json(folder/'initialization.json',init)
        write_json(folder/'config.json',{'training':cfg,'architecture':p['architecture'],'data_sha256':{s:b['array_sha256'] for s,b in data.items()},'protocol_sha256':p['protocol_sha256']})
        write_json(folder/'environment.json',runtime())
        groups=[{'params':[q for n,q in model.named_parameters() if is_backbone(n)],'lr':cfg['backbone_lr']},
                {'params':[q for n,q in model.named_parameters() if not is_backbone(n)],'lr':cfg['interface_lr']}]
        optimizer=torch.optim.AdamW(groups,weight_decay=cfg['weight_decay'])
        scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',factor=cfg['scheduler_factor'],patience=cfg['scheduler_patience'],min_lr=cfg['min_lr'])
        x=torch.as_tensor(data['train']['x'],dtype=torch.float32);y=torch.as_tensor(data['train']['y'],dtype=torch.float32)
        write_json(folder/'initial_validation.json',parameter_metrics(predict(model,data['val']['x']),data['val']['y']))
        keys=['epoch','stage','train_objective_with_dropout','train_eval_MSE','validation_MSE','train_eval_RMSE','validation_RMSE','lr_backbone','lr_interface','selected','seconds']
        best=float('inf');best_epoch=None;best_sha=None;start=time.perf_counter()
        with (folder/'history.tsv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=keys,delimiter='\t');writer.writeheader()
            for epoch in range(1,cfg['max_epochs']+1):
                warm=epoch<=cfg['warmup_epochs'];set_stage(model,warm);order=epoch_order(len(x),seed,epoch);total=0.
                for first in range(0,len(x),cfg['batch_size']):
                    ids=torch.as_tensor(order[first:first+cfg['batch_size']],dtype=torch.long)
                    optimizer.zero_grad(set_to_none=True);loss=(model(x[ids])-y[ids]).square().mean()
                    require(torch.isfinite(loss).item(),'Nonfinite training loss');loss.backward()
                    active=[q for q in model.parameters() if q.requires_grad]
                    require(all(q.grad is not None and torch.isfinite(q.grad).all().item() for q in active),'Invalid gradient')
                    torch.nn.utils.clip_grad_norm_(active,cfg['max_grad_norm'],error_if_nonfinite=True);optimizer.step()
                    total+=float(loss.detach())*len(ids)
                mt=parameter_metrics(predict(model,data['train']['x']),data['train']['y'])
                mv=parameter_metrics(predict(model,data['val']['x']),data['val']['y']);chosen=False
                if not warm:
                    scheduler.step(mv['parameter_MSE'])
                    if mv['parameter_MSE']<best:
                        best=mv['parameter_MSE'];best_epoch=epoch;best_sha=save_weights(folder/'best.pt',model);chosen=True
                        write_json(folder/'best_meta.json',{'epoch':epoch,'selection_split':'val','selection_metric':'parameter_MSE',
                            'value':best,'weights_sha256':best_sha,'test_labels_opened':False})
                writer.writerow({'epoch':epoch,'stage':'head_warmup' if warm else 'all_layers',
                    'train_objective_with_dropout':total/len(x),'train_eval_MSE':mt['parameter_MSE'],'validation_MSE':mv['parameter_MSE'],
                    'train_eval_RMSE':mt['parameter_RMSE'],'validation_RMSE':mv['parameter_RMSE'],
                    'lr_backbone':optimizer.param_groups[0]['lr'],'lr_interface':optimizer.param_groups[1]['lr'],
                    'selected':chosen,'seconds':time.perf_counter()-start});f.flush()
                if epoch==1 or epoch%100==0:
                    print('FIT',method,task,seed,'epoch',epoch,'train',mt['parameter_MSE'],'val',mv['parameter_MSE'],'best_epoch',best_epoch,flush=True)
                if best_epoch is not None and epoch>=cfg['minimum_epochs'] and epoch-best_epoch>=cfg['early_stopping_patience']:break
        elapsed=time.perf_counter()-start;require(best_epoch is not None,'No selected checkpoint')
        save_weights(folder/'last.pt',model);checked(folder/'best.pt',best_sha)
        model.load_state_dict(read_weights(folder/'best.pt'),strict=True)
        val=parameter_metrics(predict(model,data['val']['x']),data['val']['y'])
        require(np.isclose(val['parameter_MSE'],best,rtol=1e-6,atol=1e-12),'Checkpoint reload differs')
        status.update(status='TRAINED',best_epoch=best_epoch,epochs_completed=epoch,best_weights_sha256=best_sha,
            training_seconds_including_validation=elapsed,validation=val,
            train_at_selected_checkpoint=parameter_metrics(predict(model,data['train']['x']),data['train']['y']),
            batch_invariance=batch_check(model,data['val']['x']),checkpoint_reload_passed=True)
        write_json(folder/'status.json',status)
        print('FIT_COMPLETE',method,task,seed,'best_epoch',best_epoch,'val_MSE',best,flush=True)
    except BaseException as e:
        status.update(status='FAILED',error=repr(e),traceback=traceback.format_exc());write_json(folder/'status.json',status);raise


def train_all():
    p=protocol()
    for method in p['controls']:
        for task in p['tasks']:
            for seed in p['seeds']:train_case(method,task,seed)
    print('ALL_SCRATCH_TRAINING_COMPLETE',flush=True)


def fci_references():
    from pyscf import fci,lib
    import qcml14
    from vendor.qsector.ansatz import Ansatz
    from vendor.qsector.sector import PySCFHamiltonian
    lib.num_threads(1);p=protocol();folder=OUT/'reference';folder.mkdir(exist_ok=True);rows=[]
    for task in p['tasks']:
        root=FINE/'input_snapshot'/task;_,m=metadata(task,root);test=load_split(task,root,'test',allow_test=True)
        compiled=qcml14.operators(root,m)
        for j,index in enumerate(test['index']):
            lock=m['references'][str(int(index))];file=root/lock['path'];checked(file,lock['sha256'])
            with np.load(file,allow_pickle=False) as z:
                h1=z[lock['h1_key']].copy();eri=z[lock['eri_key']].copy();constant=float(z[lock['constant_key']])
                ci_saved=z['full_ci_aligned' if task=='lih_631gstar' else 'ci'].copy()
            h=PySCFHamiltonian(compiled.sector,h1,eri,constant);saved=ci_saved.reshape(-1);saved/=np.linalg.norm(saved)
            e_saved=float(saved@h.apply(saved));saved_residual=float(np.linalg.norm(h.apply(saved)-e_saved*saved))
            solver=fci.direct_spin1.FCI();solver.verbose=0;solver.conv_tol=1e-13;solver.max_cycle=200;solver.max_space=80
            solver.conv_tol_residual=1e-9
            e,ci=solver.kernel(h1,eri,m['n_spatial'],(m['n_electrons']//2,)*2,ecore=constant,ci0=ci_saved)
            require(solver.converged,'FCI solver did not converge')
            exact=np.asarray(ci).reshape(-1);exact/=np.linalg.norm(exact);ef=float(exact@h.apply(exact))
            residual=float(np.linalg.norm(h.apply(exact)-ef*exact));require(residual<1e-7 and abs(ef-e)<1e-9,'FCI eigenstate check failed')
            require(abs(ef-e_saved)<1e-7,'Stored and re-evaluated FCI disagree')
            ansatz=Ansatz(compiled,h,m['layers']);psi=ansatz.state(test['y'][j]);ev=float(psi@h.apply(psi)/(psi@psi))
            require(abs(ev-lock['E_VQE_Eh'])<1e-8 and ev>=ef-1e-8,'VQE label/variational check failed')
            target=folder/task;target.mkdir(exist_ok=True);np.savez_compressed(target/('point_%04d.npz'%index),ci=exact,E_FCI_Eh=ef,index=int(index),R_angstrom=test['raw'][j,0])
            row={'task':task,'index':int(index),'R_angstrom':float(test['raw'][j,0]),
                 'reference_type':'full_orbital_FCI' if task=='lih_631gstar' else 'active_space_FCI_CASCI',
                 'E_FCI_Eh':ef,'E_VQE_Eh':ev,'VQE_minus_FCI_mHa':1000*(ev-ef),
                 'fidelity_VQE_to_FCI':float((psi@exact)**2/(psi@psi)),
                 'FCI_residual_norm_Eh':residual,'stored_FCI_residual_norm_Eh':saved_residual,
                 'stored_FCI_energy_difference_Eh':e_saved-ef,'integrals_sha256':lock['sha256']}
            rows.append(row);table(folder/'fci_vqe_comparison.csv',rows)
            print('FCI_REFERENCE',task,int(index),'R',row['R_angstrom'],'VQE_gap_mHa',row['VQE_minus_FCI_mHa'],'FCI_residual',residual,flush=True)
    write_json(folder/'status.json',{'status':'COMPLETE','points':len(rows),'protocol_sha256':p['protocol_sha256']})
    print('ALL_FCI_REFERENCES_COMPLETE',flush=True)


def evaluate():
    from pyscf import lib
    import torch
    import qcml14
    from vendor.qsector.ansatz import Ansatz
    from vendor.qsector.sector import PySCFHamiltonian
    lib.num_threads(1);torch.set_num_threads(1);p=protocol()
    require(read_json(OUT/'reference/status.json')['status']=='COMPLETE','FCI references incomplete')
    references=list(csv.DictReader((OUT/'reference/fci_vqe_comparison.csv').open()))
    metrics=[];points=[]
    for task in p['tasks']:
        root=FINE/'input_snapshot'/task;_,m=metadata(task,root);test=load_split(task,root,'test',allow_test=True)
        compiled=qcml14.operators(root,m)
        physical={}
        for j,index in enumerate(test['index']):
            lock=m['references'][str(int(index))]
            with np.load(root/lock['path'],allow_pickle=False) as z:
                h=PySCFHamiltonian(compiled.sector,z[lock['h1_key']],z[lock['eri_key']],float(z[lock['constant_key']]))
            with np.load(OUT/'reference'/task/('point_%04d.npz'%index),allow_pickle=False) as z:ci=z['ci'].copy();ef=float(z['E_FCI_Eh'])
            a=Ansatz(compiled,h,m['layers']);vqe=a.state(test['y'][j]);ev=float(vqe@h.apply(vqe)/(vqe@vqe))
            physical[int(index)]=(a,h,vqe,ci,ef,ev)
        for method in ['finetune']+list(p['controls']):
            for seed in p['seeds']:
                folder=(FINE if method=='finetune' else OUT/method)/task/('seed%d'%seed)
                status=read_json(folder/'status.json');require(status['status'] in ['COMPLETED','TRAINED'],'Incomplete model')
                best=read_json(folder/'best_meta.json');checked(folder/'best.pt',best['weights_sha256'])
                require(best['selection_split']=='val' and not best['test_labels_opened'],'Test-based selection')
                model=FeatureTransformer(m['input_dim'],m['n_parameters'],**p['architecture']);model.load_state_dict(read_weights(folder/'best.pt'),strict=True)
                if method=='finetune':
                    with np.load(folder/'test_predictions.npz',allow_pickle=False) as z:pred=z['theta_pred'].copy()
                    check=predict(model,test['x']);require(np.allclose(check,pred,rtol=1e-5,atol=1e-6),'Received fine-tuned predictions differ')
                else:
                    pred=predict(model,test['x']);np.savez_compressed(folder/'test_predictions.npz',theta_pred=pred,theta_VQE=test['y'],index=test['index'],R_angstrom=test['raw'][:,0])
                records=[]
                for j,index in enumerate(test['index']):
                    a,h,vqe,ci,ef,ev=physical[int(index)];state=a.state(pred[j]);norm=float(state@state);eq=float(state@h.apply(state)/norm)
                    require(eq>=ef-1e-8,'Predicted energy below matched FCI')
                    reference=next(r for r in references if r['task']==task and int(r['index'])==int(index))
                    delta_v=1000*(eq-ev);delta_f=1000*(eq-ef);label_gap=1000*(ev-ef)
                    require(abs(delta_f-delta_v-label_gap)<1e-8,'Energy error decomposition failed')
                    row={'task':task,'method':method,'seed':seed,'index':int(index),'R_angstrom':float(test['raw'][j,0]),
                         'FCI_reference_type':reference['reference_type'],'E_FCI_Eh':ef,'E_VQE_Eh':ev,'E_QCML_Eh':eq,
                         'VQE_minus_FCI_mHa':label_gap,'QCML_minus_VQE_mHa':delta_v,'QCML_minus_FCI_mHa':delta_f,
                         'fidelity_QCML_to_VQE':float((state@vqe)**2/(norm*(vqe@vqe))),
                         'fidelity_QCML_to_FCI':float((state@ci)**2/norm),'fidelity_VQE_to_FCI':float(reference['fidelity_VQE_to_FCI']),
                         'prediction_VQE_steps':0}
                    records.append(row);points.append(row)
                mv=np.array([r['QCML_minus_VQE_mHa'] for r in records]);mf=np.array([r['QCML_minus_FCI_mHa'] for r in records])
                met={'task':task,'method':method,'seed':seed,'n_train':m['counts']['train'],'n_val':m['counts']['val'],'n_test':m['counts']['test'],
                    'input_dim':m['input_dim'],'output_dim':m['n_parameters'],'best_epoch':status['best_epoch'],'epochs_completed':status['epochs_completed'],
                    'validation_parameter_MSE':status['validation']['parameter_MSE'],
                    'train_parameter_MSE':status['train_at_selected_checkpoint']['parameter_MSE'],
                    **{'test_'+k:v for k,v in parameter_metrics(pred,test['y']).items() if k in ['parameter_MSE','parameter_RMSE']},
                    'energy_RMSE_vs_VQE_mHa':float(np.sqrt(np.mean(mv**2))),'energy_max_abs_vs_VQE_mHa':float(max(abs(mv))),
                    'energy_RMSE_vs_FCI_mHa':float(np.sqrt(np.mean(mf**2))),'energy_max_abs_vs_FCI_mHa':float(max(abs(mf))),
                    'minimum_fidelity_to_VQE':min(r['fidelity_QCML_to_VQE'] for r in records),
                    'minimum_fidelity_to_FCI':min(r['fidelity_QCML_to_FCI'] for r in records),
                    'training_seconds':status['training_seconds_including_validation'],
                    'test_selected':False,'prediction_VQE_steps':0}
                metrics.append(met)
                target=OUT/'evaluation'/method/task/('seed%d'%seed);target.mkdir(parents=True,exist_ok=True)
                table(target/'test_results.csv',records);write_json(target/'metrics.json',met)
                print('EVALUATED',method,task,seed,'RMSE_VQE',met['energy_RMSE_vs_VQE_mHa'],'RMSE_FCI',met['energy_RMSE_vs_FCI_mHa'],flush=True)
    table(OUT/'all_test_points.csv',points);table(OUT/'per_seed_metrics.csv',metrics)
    summary=[]
    for task in p['tasks']:
        for method in ['finetune']+list(p['controls']):
            group=[r for r in metrics if r['task']==task and r['method']==method];row={'task':task,'method':method,'seeds':len(group)}
            for key in ['energy_RMSE_vs_VQE_mHa','energy_RMSE_vs_FCI_mHa','test_parameter_RMSE']:
                x=np.array([r[key] for r in group]);row['mean_'+key]=float(x.mean());row['sample_sd_'+key]=float(x.std(ddof=1))
            row['maximum_error_vs_VQE_mHa']=max(r['energy_max_abs_vs_VQE_mHa'] for r in group)
            row['maximum_error_vs_FCI_mHa']=max(r['energy_max_abs_vs_FCI_mHa'] for r in group)
            summary.append(row)
    table(OUT/'summary.csv',summary);write_json(OUT/'status.json',{'status':'COMPLETE','protocol_sha256':p['protocol_sha256'],'models':len(metrics),'physical_model_geometry_pairs':len(points),'all_test_points_retained':True})
    print('COMPARISON_COMPLETE',json.dumps(summary),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','train','references','evaluate']);a=p.parse_args()
    {'prepare':prepare,'train':train_all,'references':fci_references,'evaluate':evaluate}[a.action]()
