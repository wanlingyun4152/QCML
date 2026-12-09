"""Read/reuse old canonical references; compute NEW points with PySCF only.
Gauge uses RHF orbitals/overlaps only. FCI is a quality reference, not an ML input.
"""
from pathlib import Path
import time
import numpy as np
from .common import checked, bounded_npz, read, write, sha
from .orbitals import block_keys, anchor_rotation, rotate_integrals, rotate_ci


def molecule(basis,R,log=None):
    from pyscf import gto
    mol=gto.M(atom=[('Li',(0.,0.,0.)),('H',(0.,0.,float(R)))],basis=basis,
              unit='Angstrom',charge=0,spin=0,symmetry=True,cart=False,verbose=4 if log else 0)
    if log is not None:
        mol.stdout=log
    mol.max_memory=6000
    if mol.nelec!=(2,2):
        raise RuntimeError('Unexpected electron count')
    return mol


def sym_labels(mol,C,S=None):
    from pyscf import symm
    return [str(x) for x in symm.label_orb_symm(mol,mol.irrep_name,mol.symm_orb,C,s=S,check=True)]


def original_reference(plan,index,log=None):
    lock=plan['reference_locks'][str(index)]
    d=Path(plan['reference_suite'])/'runs'/('task_%02d'%index)
    for name,h in lock['files'].items():
        checked(d/name,h)
    res=read(d/'result.json')
    z=bounded_npz(d/'reference_integrals.npz')
    ci=np.load(d/'full_ci.npy',allow_pickle=False)
    t=lock['task'];n=t['expected_spatial_orbitals'];mol=molecule(t['basis'],t['R_angstrom'],log)
    if mol.nao_nr()!=n or z['mo_coeff'].shape!=(n,n) or z['h1_mo'].shape!=(n,n) or z['eri_chemist'].shape!=(n,)*4:
        raise ValueError('Reference dimensions do not match task')
    S=np.asarray(mol.intor_symmetric('int1e_ovlp'))
    if not np.allclose(S,z['overlap_ao'],rtol=1e-9,atol=1e-9):
        raise RuntimeError('Current PySCF AO metric differs from locked reference')
    if np.max(abs(z['mo_coeff'].T@S@z['mo_coeff']-np.eye(n)))>1e-8:
        raise RuntimeError('Reference MO orthogonality failed')
    out={'mol':mol,'C':z['mo_coeff'],'eps':z['mo_energy_Eh'],'occ':z['mo_occ'],
         'h':z['h1_mo'],'eri':z['eri_chemist'],'enuc':float(z['enuc']),'S':S,'ci':ci,
         'E_RHF':res['RHF_energy_Eh'],'E_FCI':res['full_FCI']['E_total_Eh'],
         'FCI':res['full_FCI'],'symmetries':sym_labels(mol,z['mo_coeff'],S),
         'provenance':{'kind':'reused_stage2','reference_index':index,'input_hashes':lock['files'],
                       'SCF_performed_here':False,'FCI_performed_here':False}}
    return out


def match_reference(plan,basis,R):
    matches=[int(k) for k,v in plan['reference_locks'].items()
             if v['task']['basis']==basis and abs(v['task']['R_angstrom']-float(R))<1e-10]
    if len(matches)>1:
        raise ValueError('Ambiguous reference geometry')
    return matches[0] if matches else None


def fci_solution(mol,h,eri,enuc,thresholds,log):
    from pyscf import fci
    n=len(h);solver=fci.direct_spin1.FCI(mol);solver.stdout=log;solver.verbose=4
    solver.conv_tol=thresholds['fci_energy_tol_Eh']
    solver.conv_tol_residual=thresholds['fci_internal_residual_Eh']
    # Register this supported dynamic attribute for PySCF's dump_flags self-check.
    solver._keys=set(solver._keys)|{'conv_tol_residual'}
    solver.max_cycle=200;solver.max_space=40;solver.max_memory=6000
    ts=time.perf_counter()
    e,ci=solver.kernel(h,eri,n,(2,2),ecore=enuc)
    ci=np.asarray(ci);e=float(e);norm=float(np.vdot(ci,ci).real)
    h2=solver.absorb_h1e(h,eri,n,(2,2),.5)
    hc=solver.contract_2e(h2,ci,n,(2,2))
    residual=float(np.linalg.norm(hc-(e-enuc)*ci))
    S2,mult=solver.spin_square(ci,n,(2,2));dm=np.asarray(solver.make_rdm1(ci,n,(2,2)))
    checks={'solver_converged':bool(solver.converged),'norm':abs(norm-1)<thresholds['norm_error'],
            'residual':residual<thresholds['fci_residual_Eh'],'S2':abs(float(S2))<thresholds['abs_S2'],
            'rdm1_trace':abs(float(np.trace(dm))-4)<1e-8,
            'finite':bool(np.isfinite(e) and np.isfinite(ci).all())}
    row={'E_total_Eh':e,'E_electronic_Eh':e-enuc,'norm2':norm,'residual_norm_Eh':residual,
         'S2':float(S2),'FCI_converged':bool(solver.converged),'rdm1_trace':float(np.trace(dm)),
         'natural_occupations_descending':np.linalg.eigvalsh(dm)[::-1].tolist(),
         'seconds':time.perf_counter()-ts,'checks':checks,'numerical_checks_passed':all(checks.values()),
         'solver_conv_tol_Eh':float(solver.conv_tol),'solver_conv_tol_residual':float(solver.conv_tol_residual)}
    return row,ci


def canonical_reference(plan,basis,R,out,log):
    """Reuse exact old geometries. New geometries are computed independently."""
    from pyscf import scf,ao2mo
    idx=match_reference(plan,basis,R)
    if idx is not None:
        return original_reference(plan,idx,log)
    out=Path(out);T=plan['thresholds'];mol=molecule(basis,R,log);ts=time.perf_counter()
    mf=scf.RHF(mol);mf.chkfile=str(out/'rhf.chk');mf.conv_tol=T['rhf_energy_tol_Eh'];mf.max_cycle=200
    mf.kernel()
    write(out/'scf_status.json',{'converged':bool(mf.converged),'RHF_energy_Eh':float(mf.e_tot),
                               'seconds':time.perf_counter()-ts,'stability_analysis_performed':False})
    if not mf.converged:
        raise RuntimeError('RHF did not converge')
    order=np.argsort(mf.mo_energy,kind='stable');C=np.asarray(mf.mo_coeff[:,order]);eps=np.asarray(mf.mo_energy[order]);occ=np.asarray(mf.mo_occ[order])
    block_keys(occ,['placeholder']*len(occ))
    S=mf.get_ovlp();err=float(np.max(abs(C.T@S@C-np.eye(C.shape[1]))))
    if err>1e-8:
        raise RuntimeError('Canonical MO orthogonality failed')
    h=C.T@mf.get_hcore()@C;eri=ao2mo.restore(1,ao2mo.kernel(mol,C),len(occ));enuc=float(mol.energy_nuc())
    fcirow,ci=fci_solution(mol,h,eri,enuc,T,log)
    write(out/'canonical_fci.json',fcirow)
    if not fcirow['numerical_checks_passed']:
        np.save(out/'failed_fci_ci.npy',ci,allow_pickle=False)
        raise RuntimeError('FCI quality failed: '+str([k for k,v in fcirow['checks'].items() if not v]))
    if fcirow['E_total_Eh']>float(mf.e_tot)+1e-7:
        raise RuntimeError('FCI above RHF')
    return {'mol':mol,'C':C,'eps':eps,'occ':occ,'h':h,'eri':eri,'enuc':enuc,'S':S,'ci':ci,
            'E_RHF':float(mf.e_tot),'E_FCI':fcirow['E_total_Eh'],'FCI':fcirow,
            'symmetries':sym_labels(mol,C,S),
            'provenance':{'kind':'new_geometry','SCF_performed_here':True,'FCI_performed_here':True,
                          'canonical_reference_seconds':time.perf_counter()-ts}}


def aligned_reference(plan,canonical,anchor,out):
    """Numerically verify the orbital change against the same physical reference."""
    from pyscf import gto
    from qsector.sector import Sector,PySCFHamiltonian
    from pyscf.fci.addons import transform_ci_for_orbital_rotation
    out=Path(out);n=len(canonical['occ']);T=plan['thresholds']
    ka=block_keys(anchor['occ'],anchor['symmetries']);kc=block_keys(canonical['occ'],canonical['symmetries'])
    cross=gto.intor_cross('int1e_ovlp',anchor['mol'],canonical['mol'])
    Q,gauge=anchor_rotation(anchor['C'],canonical['C'],cross,ka,kc,T['gauge_min_singular_value'])
    C=canonical['C']@Q;S=canonical['S']
    orth=float(np.max(abs(C.T@S@C-np.eye(n))))
    density=float(np.max(abs(C[:,:2]@C[:,:2].T-canonical['C'][:,:2]@canonical['C'][:,:2].T)))
    h,eri=rotate_integrals(canonical['h'],canonical['eri'],Q)
    ci=rotate_ci(canonical['ci'],Q)
    ci_pyscf=transform_ci_for_orbital_rotation(canonical['ci'],n,(2,2),Q)
    ci_transform_error=float(np.max(abs(ci-ci_pyscf)))
    s=Sector(n);ham=PySCFHamiltonian(s,h,eri,canonical['enuc']);v=ci.reshape(-1)
    norm=float(v@v);hp=ham.apply(v);e=float(v@hp/norm);r=float(np.linalg.norm(hp-canonical['E_FCI']*v))
    ehf=float(s.hf()@ham.apply(s.hf()));ss=ham.spin_square(v)
    checks={'orbital_orthogonality':orth<T['gauge_orthogonality_error'],
            'HF_density_unchanged':density<1e-8,
            'FCI_energy_unchanged':abs(e-canonical['E_FCI'])<1e-8,
            'HF_energy_unchanged':abs(ehf-canonical['E_RHF'])<1e-8,
            'FCI_residual':r<T['fci_residual_Eh'],'norm':abs(norm-1)<T['norm_error'],
            'S2':abs(ss)<T['abs_S2'],'independent_CI_transform':ci_transform_error<1e-10}
    actual_sym=sym_labels(canonical['mol'],C,S)
    checks['orbital_symmetries_preserved']=(actual_sym==anchor['symmetries'])
    checks={k:bool(v) for k,v in checks.items()}
    gauge.update({'checks':checks,'passed':all(checks.values()),'HF_energy_difference_Eh':ehf-canonical['E_RHF'],
                  'FCI_energy_difference_Eh':e-canonical['E_FCI'],'FCI_residual_Eh':r,
                  'CI_transform_max_abs_difference':ci_transform_error,
                  'HF_density_max_abs_difference':density,
                  'canonical_fock_offdiagonal_after_rotation':float(np.max(abs(Q.T@np.diag(canonical['eps'])@Q-np.diag(np.diag(Q.T@np.diag(canonical['eps'])@Q))))),
                  'orbital_symmetries':actual_sym})
    write(out/'gauge.json',gauge)
    if not gauge['passed']:
        raise RuntimeError('Gauge invariance failed: '+str([k for k,v in checks.items() if not v]))
    np.savez_compressed(out/'reference_gauge.npz',h1_mo=h,eri_chemist=eri,enuc=canonical['enuc'],
                        mo_coeff_aligned=C,mo_coeff_canonical=canonical['C'],rotation_current_to_anchor=Q,
                        mo_energy_canonical_Eh=canonical['eps'],mo_occ=canonical['occ'],
                        overlap_ao=S,full_ci_aligned=ci,
                        anchor_overlap=cross)
    summary={'source':canonical['provenance'],'E_RHF_Eh':canonical['E_RHF'],
             'E_full_FCI_Eh':canonical['E_FCI'],'FCI':canonical['FCI'],
             'gauge_sha256':sha(out/'gauge.json'),'reference_gauge_sha256':sha(out/'reference_gauge.npz'),
             'canonical_HOMO_Eh':float(canonical['eps'][1]),'canonical_LUMO_Eh':float(canonical['eps'][2]),
             'all_spatial_orbitals_retained':True,'RHF_stability_analysis_performed':False}
    write(out/'reference.json',summary)
    return s,ham,ci.reshape(-1),summary,gauge
