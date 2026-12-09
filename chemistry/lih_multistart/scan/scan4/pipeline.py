from pathlib import Path
import contextlib
import time
import traceback
import platform
import os
import numpy as np
from .common import read,write,sha,now,locked_plan,load_backend,set_threads,environment,bounded_npz,checked
from .protocol import BASES
from .references import original_reference,canonical_reference,aligned_reference,molecule
from .labels import optimize_start,label_quality,build_parameter_map
from .orbitals import block_keys,wedge2,rotate_integrals,rotate_ci


def write_maps(suite):
    from qsector.algebra import pool
    suite=Path(suite);records={}
    for b,m,nparams in BASES:
        ops,labels=pool(m,2,'uccsd')
        if len(ops)!=nparams:
            raise RuntimeError('Parameter count changed')
        path=suite/'parameter_maps'/('m%02d.json'%m)
        if path.exists():
            raise ValueError('Refusing to replace parameter map')
        write(path,build_parameter_map(ops,labels));records[str(m)]=sha(path)
    write(suite/'parameter_map_hashes.json',records)


def covariance_check():
    """Small exact algebra test: UCCSD spans are closed under occ/vir rotations."""
    from scipy.linalg import block_diag
    from qsector.sector import Sector,CompiledPool
    from qsector.algebra import pool
    from qsector.ansatz import evolve
    rng=np.random.default_rng(731);s=Sector(4)
    Q=block_diag(np.linalg.qr(rng.normal(size=(2,2)))[0],np.linalg.qr(rng.normal(size=(2,2)))[0])
    D=wedge2(Q);B=np.kron(D,D)
    ops,_=pool(4,2,'uccsd');cp=CompiledPool(s,ops)
    theta=rng.normal(0,.07,size=cp.nops);A=cp.combine(theta).toarray();transformed=B.T@A@B
    design=np.stack([m.toarray().ravel() for m in cp.matrices],axis=1)
    coeff,_,rank,_=np.linalg.lstsq(design,transformed.ravel(),rcond=1e-12)
    reconstructed=cp.combine(coeff)
    error=float(np.max(abs(reconstructed.toarray()-transformed)))
    psi_old=evolve(cp.combine(theta),s.hf());psi_new=evolve(reconstructed,s.hf())
    psi_fold=B.T@psi_old
    state_error=float(np.max(abs(psi_new-psi_fold)))
    # Both spin sectors doubly occupy the occupied block, so HF determinant phase is det(Qocc)^2=+1.
    passed=error<1e-10 and state_error<1e-10 and rank==cp.nops
    if not passed:
        raise RuntimeError('Small orbital/UCCSD covariance test failed')
    return {'n_spatial':4,'operator_span_error':error,'state_error':state_error,
            'rank':int(rank),'passed':True,'scope':'small exact algebra, not all floating-point parameter regions'}


def preflight(suite,threads):
    suite=Path(suite).expanduser().resolve();plan=locked_plan(suite)
    out=suite/'preflight';out.mkdir(exist_ok=False)
    status={'status':'RUNNING','stage':'load_dependencies','started_UTC':now(),
            'ML_training_performed':False,'ML_final_test_evaluated':False,
            'resources':{'hostname':platform.node(),'threads':threads,'slurm_job_id':os.environ.get('SLURM_JOB_ID'),'array_task_id':os.environ.get('SLURM_ARRAY_TASK_ID')}}
    write(out/'status.json',status)
    try:
        env=environment();write(out/'environment.json',env)
        if not env['ready']:
            raise RuntimeError('Missing numerical dependencies')
        load_backend(plan['backend_package']);set_threads(threads);write_maps(suite)
        write(out/'algebra_covariance.json',covariance_check())
        from qsector.algebra import pool
        from qsector.sector import CompiledPool
        from qsector.ansatz import Ansatz
        map_hashes=read(suite/'parameter_map_hashes.json');anchor_checks=[];new_checks=[]
        for bidx,(basis,n,nparams) in enumerate(BASES):
            logdir=out/('basis_%d'%bidx);logdir.mkdir()
            with (logdir/'pyscf.log').open('w',encoding='utf-8') as log:
                status.update(stage='anchor',basis=basis);write(out/'status.json',status)
                anchor=original_reference(plan,plan['anchor_reference_indices'][bidx],log)
                ad=suite/'anchors'/('basis_%d'%bidx);ad.mkdir(exist_ok=False)
                np.savez_compressed(ad/'rhf_anchor.npz',mo_coeff=anchor['C'],mo_occ=anchor['occ'],mo_energy_Eh=anchor['eps'])
                write(ad/'anchor.json',{'basis':basis,'R_angstrom':plan['anchor_R_angstrom'],
                                       'symmetries':anchor['symmetries'],'source':anchor['provenance'],
                                       'uses_VQE_or_FCI_labels_for_gauge':False,
                                       'sha256':sha(ad/'rhf_anchor.npz')})
                # Existing five geometries: no RHF/FCI rerun, but new gauge/H-action checks.
                for idx in range(bidx*5,(bidx+1)*5):
                    status.update(stage='existing_reference_gauge',reference_index=idx);write(out/'status.json',status)
                    cur=original_reference(plan,idx,log);d=logdir/('reference_%02d'%idx);d.mkdir()
                    _,_,_,ref,gauge=aligned_reference(plan,cur,anchor,d)
                    anchor_checks.append({'reference_index':idx,'basis':basis,'gauge':gauge})
                # Off-grid point tests the new SCF/FCI path, but is never exported as a training/val/test label.
                status.update(stage='new_offgrid_reference',basis=basis);write(out/'status.json',status)
                d=logdir/'offgrid_1p235';d.mkdir()
                cur=canonical_reference(plan,basis,1.235,d,log)
                s,h,ci,ref,gauge=aligned_reference(plan,cur,anchor,d)
                ops,labels=pool(n,2,'uccsd');cp=CompiledPool(s,ops);a=Ansatz(cp,h,1)
                if build_parameter_map(ops,labels)!=read(suite/'parameter_maps'/('m%02d.json'%n)):
                    raise RuntimeError('Map mismatch in preflight')
                rng=np.random.default_rng(512);theta=rng.normal(0,.001,size=nparams)
                e,g=a.value_grad(theta);direction=rng.normal(size=nparams);direction/=np.linalg.norm(direction);eps=2e-5
                fd=(a.energy(theta+eps*direction)-a.energy(theta-eps*direction))/(2*eps)
                derivative_error=float(abs(fd-g@direction))
                if derivative_error>=1e-6:
                    raise RuntimeError('New-gauge molecular gradient check failed')
                status.update(stage='new_offgrid_UCCSD',basis=basis);write(out/'status.json',status)
                rr,_,_=optimize_start(a,h,ci,ref['E_full_FCI_Eh'],0,plan['optimizer'],plan['thresholds'],d/'seed0_check')
                if not rr['quality_passed']:
                    raise RuntimeError('Off-grid UCCSD seed0 quality failed')
                new_checks.append({'basis':basis,'R_angstrom':1.235,'scope':'off-grid preflight only, not exported',
                                   'directional_gradient_error':derivative_error,'result':rr,'gauge_minimum':gauge['minimum_singular_value']})
                write(out/'existing_reference_gauge_checks.json',anchor_checks)
                write(out/'new_geometry_checks.json',new_checks)
        status.update(status='PASSED',stage='complete',anchor_count=3,old_reference_checks=15,new_offgrid_checks=3,
                      parameter_map_hashes=map_hashes)
    except Exception as exc:
        status.update(status='FAILED',error=repr(exc),traceback=traceback.format_exc());raise
    finally:
        status['finished_UTC']=now();write(out/'status.json',status)
    print('preflight_status = PASSED')


def run_point(suite,index,threads):
    suite=Path(suite).expanduser().resolve();plan=locked_plan(suite)
    pre=read(suite/'preflight/status.json')
    if pre['status']!='PASSED':
        raise RuntimeError('Physical preflight has not passed')
    if not 0<=index<len(plan['tasks']):
        raise ValueError('Point index out of range')
    task=plan['tasks'][index];out=suite/'runs'/('point_%04d'%index);out.mkdir(exist_ok=False)
    status={'status':'RUNNING','stage':'reference','task':task,'started_UTC':now(),
            'ML_training_performed':False,'ML_final_test_evaluated':False,
            'resources':{'hostname':platform.node(),'threads':threads,'slurm_job_id':os.environ.get('SLURM_JOB_ID'),'array_task_id':os.environ.get('SLURM_ARRAY_TASK_ID')}}
    write(out/'status.json',status);t0=time.perf_counter()
    try:
        load_backend(plan['backend_package']);set_threads(threads)
        from qsector.algebra import pool
        from qsector.sector import CompiledPool
        from qsector.ansatz import Ansatz
        checked(suite/'parameter_maps'/('m%02d.json'%task['n_spatial']),pre['parameter_map_hashes'][str(task['n_spatial'])])
        with (out/'pyscf.log').open('w',encoding='utf-8') as log:
            anchor=original_reference(plan,plan['anchor_reference_indices'][task['basis_index']],log)
            saved=read(suite/'anchors'/('basis_%d'%task['basis_index'])/'anchor.json')
            checked(suite/'anchors'/('basis_%d'%task['basis_index'])/'rhf_anchor.npz',saved['sha256'])
            cur=canonical_reference(plan,task['basis'],task['R_angstrom'],out,log)
            status['stage']='orbital_gauge';write(out/'status.json',status)
            s,h,ci,ref,gauge=aligned_reference(plan,cur,anchor,out)
        if s.norb!=task['n_spatial']:
            raise ValueError('Orbital dimension mismatch')
        ts=time.perf_counter();ops,labels=pool(s.norb,2,'uccsd');cp=CompiledPool(s,ops);a=Ansatz(cp,h,1)
        if a.nparams!=task['n_parameters'] or build_parameter_map(ops,labels)!=read(suite/'parameter_maps'/('m%02d.json'%s.norb)):
            raise RuntimeError('Parameter order changed')
        compile_seconds=time.perf_counter()-ts
        status['stage']='three_starts';write(out/'status.json',status)
        rows=[];thetas=[];states=[]
        for seed in plan['optimizer']['seeds']:
            rr,theta,state=optimize_start(a,h,ci,ref['E_full_FCI_Eh'],seed,plan['optimizer'],plan['thresholds'],out/('seed%d'%seed))
            rows.append(rr);thetas.append(theta);states.append(state)
        quality=label_quality(rows,thetas,states,plan['thresholds'])
        features={'R_angstrom':task['R_angstrom'],'n_spatial':s.norb,'n_electrons':4,'n_parameters':a.nparams,
                  'HOMO_canonical_Eh':ref['canonical_HOMO_Eh'],'LUMO_canonical_Eh':ref['canonical_LUMO_Eh']}
        result={'task':task,'seeds':rows,'quality':quality,'features':features,
                'reference':ref,'gauge_min_singular_value':gauge['minimum_singular_value'],
                'parameter_map_sha256':pre['parameter_map_hashes'][str(s.norb)],
                'compile_seconds':compile_seconds,'seconds_total':time.perf_counter()-t0,
                'qualified_under_locked_stage4_protocol':quality['passed'],
                'not_a_global_uniqueness_or_ML_accuracy_certificate':True,
                'inference_uses_only_frozen_anchor_and_current_RHF':True}
        if quality['passed']:
            np.save(out/'label_theta.npy',thetas[0],allow_pickle=False)
            result['label_sha256']=sha(out/'label_theta.npy')
        write(out/'result.json',result)
        status.update(status='COMPLETED_LABEL' if quality['passed'] else 'REVIEW_REQUIRED',stage='complete',
                      qualified_under_locked_stage4_protocol=quality['passed'])
    except Exception as exc:
        status.update(status='FAILED',error=repr(exc),traceback=traceback.format_exc());raise
    finally:
        status['finished_UTC']=now();write(out/'status.json',status)
    print('point_status = '+status['status'])
    # A scientifically unqualified label is not reported as a successful array element.
    return 0 if status['status']=='COMPLETED_LABEL' else 3
