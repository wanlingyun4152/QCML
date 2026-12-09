#!/usr/bin/env python3
"""Import an original H6 table with full VQE amplitudes; append category columns."""
import argparse
import csv
import math
from pathlib import Path
import numpy as np
from descriptors import NUMERIC,descriptor_pool,legacy_gate_count
from prepare_inputs import export
from ft.io import read_json,sha256,require


def import_table(table,out,family='uccgsd',layers=1,zero_indices=None,reference_index=None,train_size=16):
    require(train_size>=1,'Training size must be positive')
    require(1<=layers<=3 and (family=='kupccgsd' or layers==1),'Invalid ansatz/layers')
    table=Path(table)
    with table.open(encoding='utf-8-sig',newline='') as f:reader=csv.DictReader(f,delimiter='\t');fields=reader.fieldnames;rows=list(reader)
    require(rows and fields is not None,'Empty H6 table')
    require(all(k in fields for k in ['system']+NUMERIC),'H6 requires all original eight numeric descriptors and system')
    require(all(r['system']=='H6' for r in rows),'Expected only the selected H6 task')
    numeric=np.asarray([[float(r[k]) for k in NUMERIC] for r in rows],dtype=np.float64)
    require(np.isfinite(numeric).all(),'Nonfinite H6 descriptors')
    require(np.all(numeric[:,1]==12) and np.all(numeric[:,5]==6),'Expected H6/STO-3G, six spatial orbitals/six electrons')
    ops,_=descriptor_pool(6,3,family);d=len(ops)*layers
    require(np.all(numeric[:,2]==d),'Declared amplitudes do not match the selected ansatz/layers')
    require(np.all(numeric[:,3]==legacy_gate_count(6,3,family,layers)),'H6 gate descriptor differs from original definition')
    require(np.all(numeric[:,4]>0) and np.all(numeric[:,4]==np.round(numeric[:,4])),'Invalid original Pauli counts')
    required=['VQE_param%d'%i for i in range(1,d+1)];missing=[i for i,name in enumerate(required,1) if name not in fields]
    verified_zeros=[]
    if missing:
        require(zero_indices is not None,'Missing full H6 amplitudes; supply the original verified zero-index file, not guessed zeros')
        p=Path(zero_indices)
        raw_zeros=np.asarray(read_json(p) if p.suffix=='.json' else np.atleast_1d(np.loadtxt(p)),dtype=np.float64)
        require(raw_zeros.ndim==1 and np.isfinite(raw_zeros).all() and
                np.all(raw_zeros==np.round(raw_zeros)),'Zero indices must be finite integer indices')
        verified_zeros=[int(x) for x in raw_zeros]
        require(sorted(missing)==sorted(verified_zeros) and len(set(verified_zeros))==len(verified_zeros),
                'Verified zero indices must exactly match all missing amplitude columns (one-based indices)')
    theta=np.asarray([[0. if i in verified_zeros else float(r[name]) for i,name in enumerate(required,1)] for r in rows])
    require(np.isfinite(theta).all(),'Nonfinite H6 amplitude: no row filtering is permitted')
    order=np.argsort(numeric[:,0]);numeric=numeric[order];theta=theta[order];rows=[rows[i] for i in order]
    require(np.all(np.diff(numeric[:,0])>0),'Duplicate H6 geometries')
    n=len(rows);require(n>=8,'At least eight distinct H6 geometries required')
    if 'split' in fields:
        assignment=[r['split'] for r in rows];require(set(assignment)=={'train','val','test'},'Invalid original H6 split')
        split_rule='retained original table split'
    else:
        rng=np.random.RandomState(42);interior=rng.permutation(np.arange(1,n-1))
        hold=max(1,int(math.ceil(.15*n)));require(2*hold<=n-2,'Not enough H6 training geometries')
        assignment=['train']*n
        for i in interior[:hold]:assignment[int(i)]='val'
        for i in interior[hold:2*hold]:assignment[int(i)]='test'
        split_rule='seed42 geometry holdout; extrema retained in training; 15% validation and 15% test'
    candidates=[i for i,s in enumerate(assignment) if s=='train']
    chosen={candidates[int(i)] for i in np.round(np.linspace(0,len(candidates)-1,min(train_size,len(candidates)))).astype(int)}
    blocks={};refs={}
    for split in ('train','val','test'):
        indices=np.asarray([i for i,s in enumerate(assignment) if s==split and (split!='train' or i in chosen)],dtype=np.int64)
        blocks[split]={'numeric_raw':numeric[indices],'theta':theta[indices],'index':indices,
                       'R_angstrom':numeric[indices,0].copy(),
                       'sample_id':np.asarray(['H6|%s|R=%.12g'%(family,numeric[i,0]) for i in indices])}
    if reference_index is not None:
        reference_index=Path(reference_index)
        with reference_index.open(encoding='utf-8-sig',newline='') as f:provided=list(csv.DictReader(f,delimiter='\t'))
        for row in provided:
            i=int(row['index']);require(0<=i<n and float(row['R_angstrom'])==numeric[i,0],'H6 reference geometry mismatch')
            file=Path(row['path']);file=file if file.is_absolute() else reference_index.parent/file
            require(sha256(file)==row['sha256'],'H6 reference checksum mismatch')
            refs[i]={'file':str(file),'h1_key':row['h1_key'],'eri_key':row['eri_key'],'constant_key':row['constant_key'],
                     'R_angstrom':float(numeric[i,0]),'split':assignment[i],'E_VQE_Eh':float(row['E_VQE_Eh'])}
    provenance={'original_table_sha256':sha256(table),'original_numeric_columns_retained':True,
                'original_eV_units_retained':True,'split_rule':split_rule,'selected_before_training':True,
                'train_selection':'evenly spaced indices in original training pool',
                'verified_zero_index_file_sha256':sha256(zero_indices) if zero_indices else None,
                'explicit_zero_indices':verified_zeros,'energy_evaluation_requires_matched_Hamiltonians':True}
    return export(out,'h6','H6',6,6,family,layers,blocks,refs,provenance)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--table',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path);p.add_argument('--family',choices=['uccsd','uccgsd','kupccgsd'],default='uccgsd')
    p.add_argument('--layers',type=int,default=1);p.add_argument('--zero-indices',type=Path)
    p.add_argument('--reference-index',type=Path);p.add_argument('--train-size',type=int,default=16);a=p.parse_args()
    require(1<=a.layers<=3 and (a.family=='kupccgsd' or a.layers==1),'Invalid ansatz/layers')
    print(import_table(a.table,a.out,a.family,a.layers,a.zero_indices,a.reference_index,a.train_size)['counts'])


if __name__=='__main__':main()
