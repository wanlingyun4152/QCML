#!/usr/bin/env python3
"""Read-only 4-training-point orbital-frame diagnostic. No SCF/FCI/VQE solving.

Reads saved MO/CI/label arrays, evaluates overlap and H-vector contractions,
and reports three adjacent training-point pairs around the observed jump.
Never changes orbital gauges, labels, split, checkpoints or release status.
"""
from pathlib import Path
import argparse,csv,hashlib,importlib,itertools,json,math,os,platform,sys,tarfile,tempfile,time,traceback,zipfile
import numpy as np
ROOT=Path(__file__).resolve().parent
CAP=2*1024**2

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    b=json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
    p.write_text(b,encoding='utf-8')
def checked(p,h):
    p=Path(p)
    if not p.is_file() or p.is_symlink():raise ValueError('Missing/symlink input: '+str(p))
    if p.stat().st_size>64*1024**2:raise ValueError('Input size guard: '+str(p))
    if sha(p)!=h:raise ValueError('Input hash changed: '+str(p))
    return p

def safe_parent(p,protected):
    p=Path(p).expanduser().resolve()
    for r in protected:
        r=Path(r).expanduser().resolve()
        if p==r or r in p.parents:raise ValueError('Output is inside protected input: '+str(r))
    p.mkdir(parents=True,exist_ok=True);return p

def finite_real(a,name):
    a=np.asarray(a)
    if np.iscomplexobj(a) or not np.isfinite(a).all():raise ValueError('Need finite real '+name)
    return np.asarray(a,dtype=np.float64)

def determinant_pairs(n):
    return np.asarray(sorted(itertools.combinations(range(n),2),key=lambda ij:sum(1<<i for i in ij)),dtype=int)

def wedge2(M):
    """Exterior-square for arbitrary real square cross-overlap M, PySCF order."""
    M=finite_real(M,'cross-overlap')
    if M.ndim!=2 or M.shape[0]!=M.shape[1] or len(M)<2:raise ValueError('Square >=2 cross-overlap required')
    p=determinant_pairs(len(M));i,j=p[:,0],p[:,1]
    return M[i[:,None],i[None,:]]*M[j[:,None],j[None,:]]-M[i[:,None],j[None,:]]*M[j[:,None],i[None,:]]

def state_overlap(left,right,M):
    """<Psi_L|Psi_R> with nonorthogonal spatial orbital cross overlap.
    left/right are alpha-major beta-minor 2e+2e CI coefficient matrices.
    No assumption that M is orthogonal or unitary.
    """
    D=wedge2(M);left=finite_real(left,'left CI');right=finite_real(right,'right CI')
    if left.shape!=D.shape or right.shape!=D.shape:raise ValueError('CI shape/order mismatch')
    norms=float(np.sum(left**2)*np.sum(right**2))
    if norms<=0:raise ValueError('Zero CI norm')
    amp=float(np.sum(left*(D@right@D.T)));overlap=amp*amp/norms
    return amp,overlap

def local_frame(M,keys):
    M=finite_real(M,'local overlap');n=len(keys)
    if M.shape!=(n,n):raise ValueError('Local frame dimension mismatch')
    Q=np.zeros_like(M);blocks=[]
    for key in sorted(set(tuple(k) for k in keys)):
        ix=[i for i,k in enumerate(keys) if tuple(k)==key];B=M[np.ix_(ix,ix)]
        U,s,Vt=np.linalg.svd(B)
        if s[-1]<1e-8:raise ValueError('Singular adjacent-frame block: '+str(key))
        q=Vt.T@U.T;Q[np.ix_(ix,ix)]=q
        blocks.append({'block':list(key),'indices':ix,'singular_values':s.tolist(),'min_sv':float(s[-1]),
                       'det_cross_overlap_sign':float(np.linalg.slogdet(B)[0]),'det_polar_rotation':float(np.linalg.det(q)),
                       'rotation_minus_identity_frobenius':float(np.linalg.norm(q-np.eye(len(ix)))),
                       'rotation_matrix':q.tolist()})
    if np.max(abs(Q.T@Q-np.eye(n)))>1e-10:raise ValueError('Nonorthogonal local-frame transform')
    return Q,blocks

def energy(ci,h,eri,enuc):
    from pyscf.fci import direct_spin1
    n=len(h);v=finite_real(ci,'CI');norm=float(np.sum(v*v))
    hh=direct_spin1.absorb_h1e(h,eri,n,(2,2),0.5)
    hv=direct_spin1.contract_2e(hh,v,n,(2,2))+float(enuc)*v
    return float(np.sum(v*hv)/norm),float(np.linalg.norm(hv-float(np.sum(v*hv)/norm)*v))

def load_point(suite,item,hashlog):
    d=suite/'runs'/('point_%04d'%item['index'])
    for rel,h in item['files'].items():
        p=checked(d/rel,h);hashlog[str(p)]=h
    meta=read(d/'result.json');gauge=read(d/'gauge.json');task=meta['task']
    if task['split']!='train' or task['basis']!='cc-pvdz' or task['R_angstrom']!=item['R_angstrom'] or task['n_spatial']!=19:raise ValueError('Only locked cc-pVDZ TRAIN points allowed')
    def npz(p):
        with zipfile.ZipFile(p) as z:
            if sum(v.file_size for v in z.infolist())>128*1024**2:raise ValueError('Uncompressed array cap')
        with np.load(p,allow_pickle=False) as z:return {k:finite_real(z[k],k) for k in z.files}
    z=npz(d/'reference_gauge.npz');s=npz(d/'seed0/optimized.npz');theta=finite_real(np.load(d/'label_theta.npy',allow_pickle=False),'theta')
    if theta.shape!=(629,) or not np.array_equal(theta,s['theta']):raise ValueError('Saved label != seed0 theta')
    n=19;nd=n*(n-1)//2
    if z['mo_coeff_aligned'].shape!=(n,n) or s['state_ci'].size!=nd**2:raise ValueError('Array dimensions disagree')
    state=s['state_ci'].reshape(nd,nd);ref=z['full_ci_aligned'].reshape(nd,nd)
    if max(abs(float(np.sum(v*v))-1) for v in [state,ref])>1e-8:raise ValueError('CI normalization')
    keys=[('occupied' if i<2 else 'virtual',gauge['orbital_symmetries'][i]) for i in range(n)]
    return {'task':task,'meta':meta,'gauge':gauge,'z':z,'ci':state,'ref_ci':ref,'theta':theta,'keys':keys}

def environment():
    info={'python':sys.version,'executable':sys.executable,'hostname':platform.node(),'modules':{}}
    for name in ('numpy','scipy','pyscf'):
        try:m=importlib.import_module(name);info['modules'][name]={'ok':True,'version':str(m.__version__)}
        except Exception as e:info['modules'][name]={'ok':False,'error':repr(e)}
    info['ready']=all(m['ok'] for m in info['modules'].values());return info

def publish(out):
    out=Path(out);partial=Path(str(out)+'.tar.gz.partial');dest=Path(str(out)+'.tar.gz')
    if dest.exists() or partial.exists():raise ValueError('Refuse existing archive')
    files=[p for p in sorted(out.rglob('*')) if p.is_file() and not p.is_symlink()]
    if sum(p.stat().st_size for p in files)>2*CAP:raise ValueError('Content cap')
    with tarfile.open(partial,'w:gz') as tf:
        for p in files:tf.add(p,arcname=out.name+'/'+str(p.relative_to(out)),recursive=False)
    if partial.stat().st_size>CAP:partial.unlink();raise ValueError('Archive hard cap exceeded')
    partial.rename(dest);return dest

def run(suite,out_parent,threads):
    suite=Path(suite).expanduser().resolve();lock=read(ROOT/'source_lock.json')
    checked(suite/'plan.json',lock['scan_plan_sha256']);plan=read(suite/'plan.json')
    parent=safe_parent(out_parent,[suite,ROOT])
    out=Path(tempfile.mkdtemp(prefix='qcml_gauge_probe_',dir=str(parent)));hashlog={str(suite/'plan.json'):sha(suite/'plan.json')}
    report={'status':'RUNNING','scope':'four training geometries, overlaps and H-vector evaluation only; no optimization or label changes',
            'source_suite':str(suite),'input_lock_sha256':sha(ROOT/'source_lock.json'),'code_sha256':sha(__file__),
            'SCF_solved':False,'FCI_solved':False,'VQE_optimized':False,'ML_trained':False,'ML_test_read':False,'labels_modified':False}
    write(out/'status.json',report);t0=time.perf_counter();rc=1
    try:
        env=environment();report['environment']=env
        if not env['ready']:raise RuntimeError('Required imports failed; environment is unchanged')
        from pyscf import gto,lib
        from pyscf.fci import addons,cistring
        lib.num_threads(threads)
        points=[]
        for item in lock['points']:
            p=load_point(suite,item,hashlog);task=p['task'];report['stage']='point_%04d'%task['index'];write(out/'status.json',report)
            mol=gto.M(atom=[('Li',(0.,0.,0.)),('H',(0.,0.,task['R_angstrom']))],basis='cc-pvdz',unit='Angstrom',charge=0,spin=0,symmetry=True,cart=False,verbose=0)
            z=p['z'];C=z['mo_coeff_aligned'];S=mol.intor('int1e_ovlp');n=len(C)
            if mol.nao_nr()!=19 or mol.nelectron!=4 or max(abs(S-z['overlap_ao']).flat)>1e-10:raise ValueError('Rebuilt AO overlap differs from saved metric')
            if max(abs(C.T@S@C-np.eye(n)).flat)>1e-8:raise ValueError('MO orthonormality')
            strings=np.asarray(cistring.make_strings(range(n),2))
            own=np.array([sum(1<<int(i) for i in pr) for pr in determinant_pairs(n)])
            if not np.array_equal(strings,own):raise ValueError('PySCF determinant ordering mismatch')
            E,res=energy(p['ci'],z['h1_mo'],z['eri_chemist'],z['enuc'])
            EF,resF=energy(p['ref_ci'],z['h1_mo'],z['eri_chemist'],z['enuc'])
            if abs(E-p['meta']['seeds'][0]['E_total_Eh'])>1e-9 or abs(EF-p['meta']['reference']['E_full_FCI_Eh'])>1e-9 or resF>1e-6:raise ValueError('Energy replay failed')
            # VQE residual is diagnostic, not required small: ansatz is approximate.
            amp,selfov=state_overlap(p['ci'],p['ci'],C.T@S@C)
            if abs(selfov-1)>1e-8:raise ValueError('Physical self-overlap failed')
            p['mol']=mol;p['point_diagnostic']={'index':task['index'],'R_angstrom':task['R_angstrom'],'split':task['split'],
                'replayed_VQE_energy_Eh':E,'saved_VQE_energy_Eh':p['meta']['seeds'][0]['E_total_Eh'],
                'replayed_FCI_energy_Eh':EF,'VQE_residual_diagnostic_Eh':res,'FCI_residual_Eh':resF,'physical_self_overlap_squared':selfov,
                'anchor_block_min_sv':[{k:b[k] for k in ('block','minimum_singular_value')} for b in p['gauge']['blocks']]}
            points.append(p);print('verified point',task['index'],'R=',task['R_angstrom'],flush=True)
        mp=suite/'parameter_maps/m19.json';checked(mp,lock['parameter_map_sha256']);hashlog[str(mp)]=sha(mp);mapping=read(mp)
        pairs=[];term_rows=[]
        for left,right in zip(points,points[1:]):
            if left['keys']!=right['keys']:raise ValueError('Frame column labels disagree')
            report['stage']='pair_%.2f_%.2f'%(left['task']['R_angstrom'],right['task']['R_angstrom']);write(out/'status.json',report)
            cross=gto.intor_cross('int1e_ovlp',left['mol'],right['mol']);M=left['z']['mo_coeff_aligned'].T@cross@right['z']['mo_coeff_aligned']
            Q,blocks=local_frame(M,left['keys']);D=wedge2(Q);rd=D.T@right['ci']@D
            physical,ov=state_overlap(left['ci'],right['ci'],M)
            independent=float(addons.overlap(left['ci'],right['ci'],19,(2,2),s=M))
            localphysical,ov_local=state_overlap(left['ci'],rd,M@Q)
            transform_independent=addons.transform_ci_for_orbital_rotation(right['ci'],19,(2,2),Q)
            coordinate0=float(np.sum(left['ci']*right['ci'])**2/(np.sum(left['ci']**2)*np.sum(right['ci']**2)))
            coordinate1=float(np.sum(left['ci']*rd)**2/(np.sum(left['ci']**2)*np.sum(rd**2)))
            if abs(physical-independent)>1e-9 or abs(physical-localphysical)>1e-9 or np.max(abs(rd-transform_independent))>1e-9 or ov>1+1e-8:raise ValueError('Independent overlap/rotation check failed')
            dt=right['theta']-left['theta'];dr=right['task']['R_angstrom']-left['task']['R_angstrom']
            row={'R_left':left['task']['R_angstrom'],'R_right':right['task']['R_angstrom'],'indices':[left['task']['index'],right['task']['index']],
                'delta_R_Angstrom':dr,'raw_parameter_RMSE':float(np.sqrt(np.mean(dt**2))),'raw_parameter_max_abs':float(abs(dt).max()),
                'raw_parameter_RMSE_per_Angstrom':float(np.sqrt(np.mean(dt**2))/dr),
                'physical_overlap_amplitude':physical,'physical_overlap_squared':ov,'pyscf_overlap_amplitude':independent,
                'overlap_amplitude_check_error':abs(physical-independent),'physical_overlap_after_local_frame_change_squared':ov_local,
                'physical_amplitude_gauge_invariance_error':abs(physical-localphysical),
                'coordinate_only_CI_overlap_squared_NOT_physical':coordinate0,
                'locally_aligned_coordinate_CI_overlap_squared_NOT_physical':coordinate1,
                'independent_CI_transform_max_error':float(np.max(abs(rd-transform_independent))),
                'MO_cross_overlap':M.tolist(),'full_cross_overlap_singular_values':np.linalg.svd(M,compute_uv=False).tolist(),
                'local_blocks':blocks,'local_rotation_changes_labels':False,'parameter_remapping_performed':False,
                'interpretation':'Physical overlap uses cross-geometry AO metric; coordinate-only overlaps are NOT physical fidelity.'}
            pairs.append(row)
            for j in np.argsort(abs(dt))[::-1][:20]:
                term_rows.append({'R_left':row['R_left'],'R_right':row['R_right'],'parameter_index':int(j),'generator_label':json.dumps(mapping[int(j)]['label']),
                                  'theta_left':float(left['theta'][j]),'theta_right':float(right['theta'][j]),'difference':float(dt[j])})
        write(out/'points.json',[p['point_diagnostic'] for p in points]);write(out/'pairs.json',pairs)
        with (out/'largest_parameter_changes.tsv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(term_rows[0]),delimiter='\t');w.writeheader();w.writerows(term_rows)
        report.update(status='COMPLETED_DIAGNOSTICS',stage='done',points=4,pairs=3,problem_fixed=False,
                      caution='Diagnostics do not certify global continuity or alter any training/test label.')
        rc=0
    except Exception as e:report.update(status='FAILED',error=repr(e),traceback=traceback.format_exc())
    finally:
        changed=[p for p,h in hashlog.items() if not Path(p).is_file() or sha(p)!=h]
        report.update(input_hashes_unchanged=not changed,changed_inputs=changed,seconds=time.perf_counter()-t0)
        if changed:report['status']='FAILED';rc=1
        write(out/'inputs.json',hashlog);write(out/'status.json',report)
        import shutil
        shutil.copyfile(__file__,out/'gauge_probe.py');shutil.copyfile(ROOT/'source_lock.json',out/'source_lock.json')
        archive=publish(out)
        print('probe_status = '+report['status']);print('audit_tarball = '+str(archive));print('audit_KiB = %.3f'%(archive.stat().st_size/1024))
    return rc

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--check-env',action='store_true');p.add_argument('--scan-suite');p.add_argument('--out-parent');p.add_argument('--threads',type=int,default=1);a=p.parse_args()
    if a.check_env:
        v=environment();print(json.dumps(v,indent=2));return 0 if v['ready'] else 2
    if not a.scan_suite or not a.out_parent:p.error('--scan-suite and --out-parent are required')
    if not 1<=a.threads<=16:p.error('--threads must be 1..16')
    return run(a.scan_suite,a.out_parent,a.threads)
if __name__=='__main__':sys.exit(main())
