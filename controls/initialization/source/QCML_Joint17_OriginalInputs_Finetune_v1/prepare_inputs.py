#!/usr/bin/env python3
"""Reuse existing VQE labels; reconstruct descriptors, without VQE/FCI solving."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
import numpy as np
from descriptors import (ROOT,NUMERIC,encode,feature_names,source_schema,numeric_row,
                         hamiltonian_paulis,legacy_gate_count,descriptor_pool)
from ft.io import sha256,write_json,read_json,require


def rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f,delimiter='\t'))


def payload_sha(theta):
    buf=io.BytesIO();np.save(buf,np.asarray(theta),allow_pickle=False)
    return hashlib.sha256(buf.getvalue()).hexdigest()


def export(root,task,system,norb,nelec,family,layers,blocks,refs,provenance,parameter_map=None):
    root=Path(root);root.mkdir(parents=True,exist_ok=False)
    expanded=system!='LiH';nparams=blocks['train']['theta'].shape[1]
    source=source_schema();records=[]
    for split,block in blocks.items():
        X=encode(block['numeric_raw'],system,expanded)
        np.savez_compressed(root/(split+'.npz'),X=X,**block)
        for i,R,theta in zip(block['index'],block['R_angstrom'],block['theta']):
            records.append({'index':int(i),'R_angstrom':float(R),'split':split,'theta_npy_sha256':payload_sha(theta)})
    copied={}
    for index,ref in refs.items():
        target=root/'references'/('point_%04d.npz'%index);target.parent.mkdir(exist_ok=True)
        shutil.copyfile(ref['file'],target)
        copied[str(index)]={k:v for k,v in ref.items() if k!='file'}
        copied[str(index)].update(path=str(target.relative_to(root)),sha256=sha256(target))
    if parameter_map is not None:shutil.copyfile(parameter_map,root/'parameter_map.json')
    write_json(root/'descriptor_provenance.json',provenance)
    m={'format':'QCML_original_inputs_target_v1','task':task,'system':system,'basis':'6-31g*' if system=='LiH' else 'sto-3g',
       'n_spatial':norb,'n_electrons':nelec,'n_parameters':nparams,'family':family,'layers':layers,
       'counts':{s:len(b['index']) for s,b in blocks.items()},'input_dim':16 if expanded else 14,
       'numeric_features':NUMERIC,'input_features':feature_names(expanded),
       'source_schema_sha256':sha256(ROOT/'source_schema.json'),'source_scaler':source['scaler'],
       'target_scaler_fitted':False,'HOMO_LUMO_units':'eV; original conversion 27.2114 and ten printed decimals',
       'gate_count_protocol':'legacy first JW term per generator, ten repetitions, plus HF preparation',
       'Pauli_count_protocol':'JW Hamiltonian terms; includes identity; original symbolic cancellation and compress(1e-15)',
       'split_indices':{s:b['index'].tolist() for s,b in blocks.items()},'amplitude_rows':records,
       'references':copied,'label_optimization_performed':False,'parameter_interpolation_used':False,
       'files_sha256':{str(p.relative_to(root)):sha256(p) for p in sorted(root.rglob('*')) if p.is_file()}}
    write_json(root/'manifest.json',m)
    return m


def prepare_lih(source,out):
    source=Path(source);dataset=source/'dataset_stage4';old=read_json(dataset/'manifest.json')
    for name,h in old['files_sha256'].items():require(sha256(dataset/name)==h,'Changed LiH input: '+name)
    require(old['counts']=={'train':16,'val':30,'test':30},'Use the verified sixteen-point LiH result')
    blocks={};refs={};audit=[]
    for split in ('train','val','test'):
        with np.load(dataset/'basis_1'/(split+'.npz'),allow_pickle=False) as z:
            raw=z['X_raw'].copy();theta=z['theta'].copy();ids=z['sample_id'].copy();R=z['R_angstrom'].copy()
        index=np.asarray([int(r['point_index']) for r in rows(dataset/'basis_1'/(split+'_index.tsv'))],dtype=np.int64)
        numeric=[]
        for i,x,y in zip(index,raw,theta):
            folder=source/'references'/('point_%04d'%i);file=folder/'reference_gauge.npz';meta=read_json(folder/'reference.json')
            require(payload_sha(y)==sha256(folder/'label_theta.npy'),'LiH amplitude row changed')
            require(sha256(file)==meta['reference_gauge_sha256'],'LiH frozen integral identity changed')
            with np.load(file,allow_pickle=False) as z:
                count=len(hamiltonian_paulis(z['h1_mo'],z['eri_chemist'],float(z['enuc'])))
            numeric.append(numeric_row(x[0],16,4,434,count,x[4],x[5]))
            rec=read_json(folder/'result.json')
            refs[int(i)]={'file':str(file),'h1_key':'h1_mo','eri_key':'eri_chemist','constant_key':'enuc',
                          'R_angstrom':float(x[0]),'split':split,'E_VQE_Eh':rec['label_regeneration']['physical_quality']['E_total_Eh']}
            audit.append({'index':int(i),'R_angstrom':float(x[0]),'no_Pauli_strings':count,'reference_sha256':sha256(file)})
        blocks[split]={'numeric_raw':np.asarray(numeric,dtype=np.float64),'theta':theta,'index':index,
                       'R_angstrom':R,'sample_id':ids}
        print('LIH_DESCRIPTORS_READY split=%s n=%d'%(split,len(index)),flush=True)
    return export(out,'lih_631gstar','LiH',16,4,'uccsd',1,blocks,refs,
                  {'source_manifest_sha256':sha256(dataset/'manifest.json'),'label_arrays_retained_exactly':True,
                   'SCF_performed':False,'FCI_performed':False,'VQE_performed':False,'descriptors':audit},
                  dataset/'basis_1/parameter_map.json')


def prepare_n2(source,out):
    from pyscf import gto,scf,mcscf,ao2mo,lib
    lib.num_threads(1);source=Path(source);folder=source/'dataset/uccsd_53'
    manifest=read_json(folder/'manifest.json');geometries=read_json(folder/'geometry_manifest.json')
    for name in ['train.npz','val.npz','test.npz','geometry_manifest.json','parameter_map.json']:
        require(sha256(folder/name)==manifest['sha256'][name],'Changed original N2 input: '+name)
    blocks={};lookup={};refs={};audit=[]
    for split in ('train','val','test'):
        with np.load(folder/(split+'.npz'),allow_pickle=False) as z:
            block={'old_x':z['x'].copy(),'theta':z['theta'].copy(),'index':z['index'].copy()}
        for index,x in zip(block['index'],block['old_x']):lookup[int(index)]=x
        blocks[split]=block
    numeric={}
    for row in geometries:
        i=int(row['index']);R=float(row['R_angstrom']);x=lookup[i]
        mol=gto.M(atom=[('N',(0,0,-R/2)),('N',(0,0,R/2))],unit='Angstrom',basis='sto-3g',
                  symmetry='D2h',spin=0,charge=0,verbose=0)
        mf=scf.RHF(mol);mf.conv_tol=1e-12;mf.max_cycle=200;mf.kernel()
        if not mf.converged:mf=mf.newton();mf.conv_tol=1e-12;mf.max_cycle=200;mf.kernel()
        require(mf.converged,'N2 descriptor RHF did not converge')
        mc=mcscf.CASCI(mf,8,(5,5));mc.ncore=2
        h1,core=mc.get_h1eff();eri=ao2mo.restore(1,mc.get_h2eff(),8)
        count=len(hamiltonian_paulis(h1,eri,float(core)))
        require(abs(float(mf.mo_energy[6])-x[4])<1e-7 and abs(float(mf.mo_energy[7])-x[5])<1e-7,
                'N2 canonical frontier energy mismatch at index %d'%i)
        numeric[i]=numeric_row(R,8,10,135,count,x[4],x[5])
        file=source/'runs/uccsd_dense/references'/('r%02d'%i)/'reference.npz'
        frozen_count=None
        if file.exists():
            require(sha256(file)==row['reference_sha256'],'N2 reference identity changed')
            with np.load(file,allow_pickle=False) as z:
                frozen_count=len(hamiltonian_paulis(z['h1_active'],z['eri_active'],float(z['core_constant_Eh'])))
            require(frozen_count==count,'N2 descriptor count differs from saved Hamiltonian at index %d'%i)
            refs[i]={'file':str(file),'h1_key':'h1_active','eri_key':'eri_active','constant_key':'core_constant_Eh',
                     'R_angstrom':R,'split':row['split'],'E_VQE_Eh':float(row['E_VQE_Eh'])}
        audit.append({'index':i,'R_angstrom':R,'no_Pauli_strings':count,'frozen_reference_count':frozen_count,
                      'count_source':'RHF frozen-core Hamiltonian; no CASCI solve'})
        if (i+1)%10==0 or i==52:print('N2_DESCRIPTORS_READY=%d/53'%(i+1),flush=True)
    converted={}
    for split,old in blocks.items():
        index=old['index'];raw=np.asarray([numeric[int(i)] for i in index])
        converted[split]={'numeric_raw':raw,'theta':old['theta'],'index':index,'R_angstrom':raw[:,0].copy(),
                          'sample_id':np.asarray(['N2|uccsd|index=%02d'%i for i in index])}
    return export(out,'n2','N2',8,10,'uccsd',1,converted,refs,
                  {'source_manifest_sha256':sha256(folder/'manifest.json'),'label_arrays_retained_exactly':True,
                   'SCF_performed_for_missing_descriptors':True,'FCI_performed':False,'VQE_performed':False,
                   'Pauli_count_invariant_to_recorded_canonical_orbital_permutations_and_signs':True,
                   'all_available_frozen_reference_counts_checked':True,'descriptors':audit},folder/'parameter_map.json')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('task',choices=['lih','n2'])
    p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    return {'lih':prepare_lih,'n2':prepare_n2}[a.task](a.source,a.out)


if __name__=='__main__':main()
