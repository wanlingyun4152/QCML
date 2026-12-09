"""Read-only scientific collection; optional raw dataset release, never ML training.
No integrals/CI/theta matrices are copied into the upload archive.
"""
from pathlib import Path
import csv
import json
import shutil
import tarfile
import tempfile
from collections import Counter
import numpy as np
from .common import ROOT,read,write,sha,checked,now
from .protocol import BASES

CONTENT_CAP=20*1024**2
ARCHIVE_CAP=12*1024**2
FILE_CAP=2*1024**2
FEATURES=['R_angstrom','n_spatial','n_electrons','n_parameters','HOMO_canonical_Eh','LUMO_canonical_Eh']


def table(path,rows,fields=None):
    if not rows and fields is None:
        return
    with Path(path).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)


def inspect_points(suite):
    suite=Path(suite);plan=read(suite/'plan.json');summary=[];records=[]
    for t in plan['tasks']:
        d=suite/'runs'/('point_%04d'%t['index']);sf=d/'status.json';rf=d/'result.json'
        s=read(sf) if sf.is_file() else {'status':'NO_STATUS_FILE'}
        r=read(rf) if rf.is_file() else None
        valid=s.get('status')=='COMPLETED_LABEL' and r is not None and r.get('quality',{}).get('passed') is True
        reason=''
        if valid:
            try:
                if r['task']!=t:
                    raise ValueError('task metadata mismatch')
                checked(d/'label_theta.npy',r['label_sha256'])
                checked(suite/'parameter_maps'/('m%02d.json'%t['n_spatial']),r['parameter_map_sha256'])
                if not all(x['quality_passed'] for x in r['seeds']) or r['quality']['selected_seed']!=0:
                    raise ValueError('seed quality mismatch')
            except Exception as exc:
                valid=False;reason=repr(exc)
        seed0=r['seeds'][0] if r is not None and r.get('seeds') else {}
        summary.append({'index':t['index'],'basis':t['basis'],'R_angstrom':t['R_angstrom'],'split':t['split'],
                        'state':s.get('status','UNKNOWN'),'label_files_verified':bool(valid),'problem':reason,
                        'E_VQE_Eh':seed0.get('E_total_Eh',''),'E_FCI_Eh':seed0.get('E_full_FCI_Eh',''),
                        'delta_mEh':1000*seed0['delta_Eh'] if 'delta_Eh' in seed0 else '',
                        'gradient_inf':seed0.get('gradient_inf',''),
                        'seed_energy_spread_Eh':r['quality']['energy_spread_Eh'] if r and 'quality' in r else '',
                        'gauge_min_singular_value':r.get('gauge_min_singular_value','') if r else '',
                        'reference_reused':r['reference']['source']['kind']=='reused_stage2' if r else '',
                        'seconds':r.get('seconds_total','') if r else ''})
        records.append((t,s,r,d,valid))
    return plan,summary,records


def export_dataset(suite,plan,records):
    """Release complete, unscaled arrays only. No automatic filtering or resplitting."""
    suite=Path(suite)
    if len(records)!=len(plan['tasks']) or not all(row[-1] for row in records):
        return {'status':'NOT_RELEASED_INCOMPLETE_OR_UNQUALIFIED','path':None}
    evidence={str(t['index']):{'result_sha256':sha(d/'result.json'),'label_sha256':r['label_sha256']}
              for t,_,r,d,_ in records}
    final=suite/'dataset_stage4'
    if final.exists():
        manifest=read(final/'manifest.json')
        if manifest['source_results']!=evidence or manifest['plan_sha256']!=sha(suite/'plan.json'):
            raise RuntimeError('Existing dataset has different source evidence; refuse overwrite')
        for rel,h in manifest['files'].items():
            checked(final/rel,h)
        return {'status':'READY_FOR_LABEL_REVIEW','path':str(final),'already_existed':True}
    tmp=Path(tempfile.mkdtemp(prefix='.dataset_tmp_',dir=str(suite)))
    files={};train_cont=[]
    try:
        for bidx,(basis,n,nparams) in enumerate(BASES):
            bd=tmp/('basis_%d'%bidx);bd.mkdir()
            selected=[x for x in records if x[0]['basis']==basis]
            if len(selected)!=202:
                raise ValueError('Unexpected basis scan count')
            mp=bd/'parameter_map.json';shutil.copyfile(suite/'parameter_maps'/('m%02d.json'%n),mp)
            files[str(mp.relative_to(tmp))]=sha(mp)
            for split in ('train','val','test'):
                group=sorted([x for x in selected if x[0]['split']==split],key=lambda x:x[0]['R_angstrom'])
                X=np.array([[r['features'][k] for k in FEATURES] for t,s,r,d,v in group],dtype=np.float64)
                Y=np.stack([np.load(d/'label_theta.npy',allow_pickle=False) for t,s,r,d,v in group])
                if len(group)!=plan['split']['counts'][split] or Y.shape!=(len(group),nparams) or not np.isfinite(Y).all():
                    raise ValueError('Label array count/shape/value failure')
                ids=np.array(['LiH|%s|R=%s'%(basis,t['R_key']) for t,s,r,d,v in group])
                p=bd/(split+'.npz');np.savez_compressed(p,X_raw=X,theta=Y,sample_id=ids,
                    R_angstrom=np.array([t['R_angstrom'] for t,s,r,d,v in group]),feature_names=np.array(FEATURES))
                files[str(p.relative_to(tmp))]=sha(p)
                table(bd/(split+'_index.tsv'),[{'sample_id':str(ids[i]),'R_angstrom':t['R_angstrom'],'point_index':t['index'],
                    'raw_point_directory':str(d),'label_sha256':r['label_sha256']} for i,(t,s,r,d,v) in enumerate(group)])
                ip=bd/(split+'_index.tsv');files[str(ip.relative_to(tmp))]=sha(ip)
                if split=='train':
                    for i in range(1,len(group)):
                        dr=float(X[i,0]-X[i-1,0]);delta=Y[i]-Y[i-1]
                        train_cont.append({'basis':basis,'R_left':float(X[i-1,0]),'R_right':float(X[i,0]),
                                           'delta_R':dr,'parameter_RMSE_step':float(np.sqrt(np.mean(delta**2))),
                                           'parameter_max_abs_step':float(abs(delta).max()),
                                           'parameter_RMSE_per_Angstrom':float(np.sqrt(np.mean(delta**2))/dr),
                                           'note':'training geometries only; descriptive, not a smoothness proof'})
        table(tmp/'training_parameter_continuity.tsv',train_cont)
        files['training_parameter_continuity.tsv']=sha(tmp/'training_parameter_continuity.tsv')
        write(tmp/'split.json',plan['split']);files['split.json']=sha(tmp/'split.json')
        write(tmp/'manifest.json',{'status':'READY_FOR_LABEL_REVIEW','created_UTC':now(),
             'plan_sha256':sha(suite/'plan.json'),'source_results':evidence,'files':files,
             'feature_names':FEATURES,'feature_scaler_fitted':False,
             'numeric_feature_units':['Angstrom','count','count','count','Hartree','Hartree'],
             'full_zero_labels_retained':True,'legacy_checkpoint_compatible':False,
             'n_parameters_by_basis':{b:n for b,m,n in BASES},
             'ML_training_performed':False,'ML_final_test_evaluated':False,
             'required_next_step':'Review geometry/gauge/label diagnostics; fit scalers on TRAIN ONLY; explicitly adapt source/target heads and inputs.',
             'no_global_parameter_smoothness_or_uniqueness_claim':True})
        if final.exists():
            raise RuntimeError('Another collector created dataset; do not overwrite')
        tmp.rename(final)
    except Exception:
        # Keep partial export for diagnostics; never report it as a usable dataset.
        write(tmp/'EXPORT_FAILED.json',{'status':'FAILED','do_not_use':True})
        raise
    return {'status':'READY_FOR_LABEL_REVIEW','path':str(final),'already_existed':False}


def publish_archive(out,cap=ARCHIVE_CAP):
    out=Path(out);partial=Path(str(out)+'.tar.gz.partial');final=Path(str(out)+'.tar.gz')
    if final.exists() or partial.exists():
        raise ValueError('Archive target already exists')
    with tarfile.open(partial,'w:gz',compresslevel=6) as tf:
        for p in sorted(out.rglob('*')):
            if p.is_file() and not p.is_symlink():
                tf.add(p,arcname=out.name+'/'+str(p.relative_to(out)),recursive=False)
    if partial.stat().st_size>cap:
        partial.unlink()
        raise RuntimeError('12 MiB archive hard limit exceeded; formal archive NOT published')
    partial.rename(final);return final


def collect(suite,release=True):
    suite=Path(suite).expanduser().resolve();plan,summary,records=inspect_points(suite)
    out=Path(tempfile.mkdtemp(prefix='qcml_uccsd_scan_audit_',dir=str(suite.parent)))
    table(out/'point_summary.tsv',summary)
    counts=Counter(r['state'] for r in summary)
    export={'status':'NOT_REQUESTED','path':None}
    if release:
        try:export=export_dataset(suite,plan,records)
        except Exception as exc:export={'status':'FAILED','error':repr(exc),'path':None}
    complete=bool(all(r[-1] for r in records) and len(records)==606)
    cs={'status':'COMPLETED_LABEL_GENERATION' if complete else 'INCOMPLETE_OR_REVIEW_REQUIRED',
        'counts':dict(counts),'verified_qualified_labels':sum(r[-1] for r in records),
        'planned_labels':606,'planned_small_random_starts':1818,'dataset':export,
        'ML_training_performed':False,'ML_final_test_evaluated':False}
    write(out/'collection_status.json',cs)
    manifest=[];used=sum(p.stat().st_size for p in out.iterdir() if p.is_file())
    candidates=[(suite/'plan.json','plan.json'),(suite/'transfer_protocol.json','transfer_protocol.json'),
                (suite/'slurm_jobs.txt','slurm_jobs.txt'),(suite/'parameter_map_hashes.json','parameter_map_hashes.json')]
    candidates += [(p,'preflight/'+str(p.relative_to(suite/'preflight'))) for p in sorted((suite/'preflight').rglob('*.json'))]
    candidates += [(p,'parameter_maps/'+p.name) for p in sorted((suite/'parameter_maps').glob('*.json'))]
    for t,s,r,d,v in records:
        for name in ('status.json','result.json','gauge.json','reference.json'):
            candidates.append((d/name,'runs/'+d.name+'/'+name))
        if not v and (d/'pyscf.log').is_file():
            with (d/'pyscf.log').open('rb') as f:
                f.seek(0,2);f.seek(max(0,f.tell()-16384));txt=f.read().decode('utf-8','replace')
            tmp=out/'failed_log_tails'/ (d.name+'.txt');tmp.parent.mkdir(parents=True,exist_ok=True)
            payload='\n'.join(txt.splitlines()[-80:]).encode('utf-8')
            if used+len(payload)<=CONTENT_CAP:tmp.write_bytes(payload);used+=len(payload)
    if export.get('path'):
        de=Path(export['path'])
        for name in ('manifest.json','split.json','training_parameter_continuity.tsv'):
            candidates.append((de/name,'dataset_metadata/'+name))
    candidates += [(ROOT/rel,'scan_source/'+rel) for rel in sorted(plan['code_sha256'])]
    for src,rel in candidates:
        row={'source':str(src),'archive_relative_path':rel,'status':'MISSING'}
        if src.is_symlink():row['status']='SKIPPED_SYMLINK'
        elif src.is_file():
            size=src.stat().st_size;row.update(bytes=size,sha256=sha(src))
            if size>FILE_CAP:row['status']='SKIPPED_FILE_CAP'
            elif used+size>CONTENT_CAP:row['status']='SKIPPED_CONTENT_BUDGET'
            else:
                dst=out/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst)
                row['status']='INCLUDED';used+=size
        manifest.append(row)
    write(out/'collection_manifest.json',manifest)
    archive=publish_archive(out)
    print('audit_tarball = '+str(archive));print('audit_MiB = %.3f'%(archive.stat().st_size/1024**2))
    print('collection_status = '+cs['status']);print('dataset_status = '+export['status'])
    return archive,cs
