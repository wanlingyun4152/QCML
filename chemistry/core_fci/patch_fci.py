#!/usr/bin/env python3
"""Build a new FCI-referenced copy of the exact QCML legacy release."""
import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal as D
import hashlib
import io
import json
import math
from pathlib import Path
from zipfile import ZipFile


ORIGINAL_MANIFEST = '9a86fe733ab1849921bd3d51d84e0aaecbd2758c11123a567251bf816929b12d'
AUDIT_ROOT = 'QCML_Energy_Data_Audit_20261113/'
DATA_ROOT = 'QCML_Legacy_Exact_Recovery/'
AUDIT_ALL = '02_legacy_FCI_all_3987_entries.csv'
AUDIT_PATCH = '01_legacy_FCI_77_affected_entries.csv'
FLOAT_TOLERANCE = D('1e-7')


def sha(b):
    return hashlib.sha256(b).hexdigest()


def obj_hash(o):
    return sha(json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode())


def archive_hash(p):
    digest=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def read_table(data, delimiter=','):
    return list(csv.DictReader(io.StringIO(data.decode('utf-8')),delimiter=delimiter))


def check_list(z,root,filename):
    for line in z.read(root+filename).decode().splitlines():
        digest,path=line.split('  ',1)
        if sha(z.read(root+path))!=digest:
            raise ValueError(f'{filename}: checksum failed for {path}')


def require(ok, why):
    if not ok: raise ValueError(why)


def json_bytes(obj):
    return (json.dumps(obj,sort_keys=True,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()


def fci_patch(blob, rows_and_values, *, prepared=False):
    """Touch only the FCI cell; preserve each other token and the line ending."""
    lines=blob.splitlines(keepends=True)
    names=lines[0].rstrip(b'\r\n').decode().split('\t')
    require(len(names)==len(set(names)) and 'FCI_energy' in names, 'Bad original FCI header')
    j,k,l=map(names.index,('FCI_energy','VQE_energy','bondlengths'))
    out=lines.copy()
    for data_i,r in rows_and_values.items():
        line_index=data_i+1
        raw=out[line_index]
        body=raw.rstrip(b'\r\n'); ending=raw[len(body):]
        cells=body.split(b'\t')
        require(len(cells)==len(names), f'Row length changed: {data_i}')
        old= D(cells[j].decode()); v=D(cells[k].decode())
        tol=D('1e-12') if prepared else D(0)
        require(abs(old-D(r['FCI_archived_Eh']))<=tol, f'Archived reference mismatch: {data_i}')
        require(abs(v-D(r['VQE_archived_Eh']))<=tol, f'Archived VQE mismatch: {data_i}')
        require(D(cells[l].decode()).quantize(D('.01'))==D(r['R_angstrom']), f'Geometry mismatch: {data_i}')
        require(cells[names.index('system')].decode()==r['system'], f'System mismatch: {data_i}')
        if prepared:
            for name in ('source_file','global_row','task','split'):
                require(cells[names.index(name)].decode()==r[name], f'{name} mismatch: {data_i}')
            require(int(cells[names.index('source_row')])==int(r['source_row_0_based']), f'Source row mismatch: {data_i}')
        new=D(r['FCI_recomputed_Eh'])
        require(new<old-FLOAT_TOLERANCE and new<v, f'Unexpected Energies: {data_i}')
        cells[j]=format(new,'f').encode()
        out[line_index]=b'\t'.join(cells)+ending
    require(len(out)==len(lines), 'Changed row count')
    for i,(before,after) in enumerate(zip(lines,out)):
        if i-1 in rows_and_values:
            b,a=before.split(b'\t'),after.split(b'\t')
            require(b[:j]+b[j+1:]==a[:j]+a[j+1:] and b[j]!=a[j], f'Edit not limited to FCI: {i}')
        else:
            require(before==after,f'Unapproved row edited: {i}')
    return b''.join(out)


def build(archive,audit,out):
    with ZipFile(archive) as orig, ZipFile(audit) as ev:
        check_list(orig,DATA_ROOT,'SHA256SUMS')
        check_list(ev,AUDIT_ROOT,'SHA256SUMS')
        patch=read_table(ev.read(AUDIT_ROOT+AUDIT_PATCH))
        all_rows=read_table(ev.read(AUDIT_ROOT+AUDIT_ALL))
        require(len(all_rows)==3987 and [r for r in all_rows if r['FCI_entry_to_update']=='yes']==patch,'Audit tables disagree')
        require(len(patch)==77 and Counter(r['system'] for r in patch)=={'LiH':65,'H4':12},'Unexpected correction count')
        require(len({r['global_row'] for r in patch})==77,'Duplicate global row in repair')
        require(sum(D(r['VQE_minus_archived_FCI_mHa'])<0 for r in patch)==51,'Unexpected negative count')
        patch_by_file=defaultdict(dict)
        for r in patch:
            patch_by_file[r['source_file']][int(r['source_row_0_based'])]=r
        old_m=orig.read(DATA_ROOT+'prepared/manifest.json')
        require(sha(old_m)==ORIGINAL_MANIFEST,'Exact recovered original manifest required')
        m=json.loads(old_m)
        require(len(m['source_inventory'])==17 and m['rows']==3987,'Base dataset inventory mismatch')
        raw,new_inventory={},[]
        for e in m['source_inventory']:
            fn=e['relative_path']; b=orig.read(DATA_ROOT+'raw/'+fn)
            require(sha(b)==e['sha256'] and len(b)==e['bytes'],f'Raw source checksum failed: {fn}')
            raw[fn]=fci_patch(b,patch_by_file.get(fn,{}))
            new_inventory.append(dict(e,sha256=sha(raw[fn]),bytes=len(raw[fn])))
        prep={n:orig.read(DATA_ROOT+'prepared/'+n) for n in m['files_sha256']}
        require(all(sha(b)==m['files_sha256'][n] for n,b in prep.items()),'Prepared input checksum failed')
        prep['samples.tsv']=fci_patch(prep['samples.tsv'],{int(r['global_row']):r for r in patch},prepared=True)
        old_inv=read_table(prep['source_inventory.tsv'],'\t')
        require([r['relative_path'] for r in old_inv]==[r['relative_path'] for r in new_inventory],'Original source inventory order changed')
        buf=io.StringIO(newline='')
        w=csv.DictWriter(buf,list(old_inv[0]),delimiter='\t');w.writeheader();w.writerows(new_inventory)
        prep['source_inventory.tsv']=buf.getvalue().encode()
        all_corrected=[]
        for u,r in zip(read_table(prep['samples.tsv'],'\t'),all_rows):
            require(u['global_row']==r['global_row'] and u['source_file']==r['source_file'] and int(u['source_row'])==int(r['source_row_0_based']),'Failed source alignment')
            raw_line=raw[u['source_file']].splitlines()[int(u['source_row'])+1] if r['FCI_entry_to_update']=='yes' else None
            v=D(r['VQE_archived_Eh'])
            e=D(r['FCI_recomputed_Eh'] if r['FCI_entry_to_update']=='yes' else r['FCI_archived_Eh'])
            require(abs(D(u['VQE_energy'])-v)<D('1e-12') and abs(D(u['FCI_energy'])-e)<D('1e-12'), 'Release energy disagrees with recorded source')
            if raw_line is not None:
                jj=raw[u['source_file']].splitlines()[0].split(b'\t').index(b'FCI_energy')
                require(D(raw_line.split(b'\t')[jj].decode())==e,'Prepared/archive new values differ')
            require(v-e>=-FLOAT_TOLERANCE,'Negative archived gap below tolerance after patch')
            all_corrected.append(dict(r,FCI_release_Eh=str(e),VQE_minus_release_FCI_mHa=str((v-e)*1000)))
        require(len(all_corrected)==3987,'Rows missing from corrected release')
        provenance={'parent_prepared_manifest_sha256':ORIGINAL_MANIFEST,
                    'parent_archive_sha256':archive_hash(archive),'evidence_archive_sha256':archive_hash(audit),
                    'affected_records':77,'affected_geometries':19,'affected_raw_files':sorted(patch_by_file),
                    'original_negative_records':51,'negative_records_after_correction':0,
                    'train_val_test_arrays_unchanged':True,'geometry_and_descriptors_unchanged':True,
                    'original_training_lock_unchanged':True,'original_vqe_energies_and_angles_unchanged':True}
        m.update(source_inventory=new_inventory,source_fingerprint=obj_hash(new_inventory),data_root='../raw',
                 files_sha256={n:sha(b) for n,b in prep.items()},reference_energy_patch=provenance)
        require(len(patch_by_file)==7,'Unexpected number of updated source files')
        out.mkdir(parents=True,exist_ok=False)
        def put(n,b):
            target=out/n;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(b)
        for n,b in raw.items():put('raw/'+n,b)
        for n,b in prep.items():put('prepared/'+n,b)
        put('prepared/manifest.json',json_bytes(m))
        put('source_lock_corrected.json',json_bytes({e['relative_path']:{'sha256':e['sha256']} for e in new_inventory}))
        put('audit/FCI_corrections.csv',ev.read(AUDIT_ROOT+AUDIT_PATCH))
        put('audit/H2O_descriptor_discrepancies.csv',ev.read(AUDIT_ROOT+'05_H2O_descriptor_discrepancies.csv'))
        put('audit/FCI_geometries.csv',ev.read(AUDIT_ROOT+'06_legacy_FCI_1342_geometries.csv'))
        with (out/'audit/legacy_energies_corrected.csv').open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,list(all_corrected[0]));w.writeheader();w.writerows(all_corrected)
        g=defaultdict(list)
        for r in all_corrected:g[r['task']].append(r)
        stats=[]
        for task,rs in g.items():
            e0=[float(r['VQE_minus_archived_FCI_mHa']) for r in rs]
            e1=[float(r['VQE_minus_release_FCI_mHa']) for r in rs]
            rmse=lambda x:math.sqrt(math.fsum(y*y for y in x)/len(x))
            stats.append(dict(task=task,records=len(rs),updated_FCI=sum(r['FCI_entry_to_update']=='yes' for r in rs),
                 negative_before=sum(v<0 for v in e0),negative_after=sum(v<0 for v in e1),
                 old_RMSE_mHa=rmse(e0),new_RMSE_mHa=rmse(e1),old_max_abs_mHa=max(map(abs,e0)),new_max_abs_mHa=max(map(abs,e1))))
        with (out/'audit/legacy_rmse_by_task.csv').open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,list(stats[0]));w.writeheader();w.writerows(stats)
        provenance['corrected_prepared_manifest_sha256']=sha((out/'prepared/manifest.json').read_bytes())
        put('FCI_CORRECTION_MANIFEST.json',json_bytes(provenance))
    print(f'PATCH_OK: 77 FCI updates in 7 raw files; 3,987 rows; fingerprints recorded in {out}')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--legacy',type=Path,required=True)
    ap.add_argument('--audit',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    build(args.legacy,args.audit,args.out)
