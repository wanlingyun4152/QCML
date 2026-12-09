#!/usr/bin/env python3
"""Verify stored FCI states with a lowest-root Lanczos solve in the full sector."""
import csv
from pathlib import Path
import numpy as np
from scipy.sparse.linalg import LinearOperator,eigsh
import controlled_comparison as cc
from ft.io import checked,read_json,write_json,sha256,require
from ft.data import metadata,load_split
import qcml14
from vendor.qsector.ansatz import Ansatz
from vendor.qsector.sector import PySCFHamiltonian
from pyscf import lib,fci


def main():
    lib.num_threads(1);p=cc.protocol();folder=cc.OUT/'reference';folder.mkdir(exist_ok=True)
    recipe={'protocol_sha256':p['protocol_sha256'],'program_sha256':sha256(__file__),
            'solver':'scipy.sparse.linalg.eigsh; full fixed-electron Hamiltonian action',
            'which':'SA','n_roots':1,'tol':1e-11,'maxiter':1000,'ncv':30,
            'initial_vector':'saved matched FCI state','acceptance_residual_Eh':1e-7,
            'maximum_saved_reference_energy_difference_Eh':1e-7,
            'note':'The original tight Davidson residual stopping test stalled at the first geometry; an independently converged full-sector Lanczos solve replaces it.'}
    write_json(folder/'reference_protocol.json',recipe);rows=[]
    for task in p['tasks']:
        root=cc.FINE/'input_snapshot'/task;_,m=metadata(task,root);test=load_split(task,root,'test',allow_test=True)
        compiled=qcml14.operators(root,m)
        for j,index in enumerate(test['index']):
            lock=m['references'][str(int(index))];file=root/lock['path'];checked(file,lock['sha256'])
            with np.load(file,allow_pickle=False) as z:
                h1=z[lock['h1_key']].copy();eri=z[lock['eri_key']].copy();constant=float(z[lock['constant_key']])
                saved=z['full_ci_aligned' if task=='lih_631gstar' else 'ci'].reshape(-1).copy()
            h=PySCFHamiltonian(compiled.sector,h1,eri,constant);saved/=np.linalg.norm(saved)
            e_saved=float(saved@h.apply(saved));saved_residual=float(np.linalg.norm(h.apply(saved)-e_saved*saved))
            op=LinearOperator((len(saved),len(saved)),matvec=h.apply,dtype=float)
            energy,vector=eigsh(op,k=1,which='SA',v0=saved,tol=1e-11,maxiter=1000,ncv=30)
            exact=vector[:,0];exact/=np.linalg.norm(exact);ef=float(exact@h.apply(exact))
            residual=float(np.linalg.norm(h.apply(exact)-ef*exact))
            require(residual<1e-7 and abs(ef-float(energy[0]))<1e-9,'FCI eigenstate check failed')
            require(abs(ef-e_saved)<1e-7,'Stored and re-evaluated FCI disagree')
            a=Ansatz(compiled,h,m['layers']);psi=a.state(test['y'][j]);ev=float(psi@h.apply(psi)/(psi@psi))
            require(abs(ev-lock['E_VQE_Eh'])<1e-8 and ev>=ef-1e-8,'VQE variational/label check failed')
            target=folder/task;target.mkdir(exist_ok=True)
            np.savez_compressed(target/('point_%04d.npz'%index),ci=exact,E_FCI_Eh=ef,index=int(index),R_angstrom=test['raw'][j,0])
            s2=float(fci.spin_op.spin_square(exact.reshape(compiled.sector.shape),m['n_spatial'],(m['n_electrons']//2,)*2)[0])
            row={'task':task,'index':int(index),'R_angstrom':float(test['raw'][j,0]),
                 'reference_type':'full_orbital_FCI' if task=='lih_631gstar' else 'active_space_FCI_CASCI',
                 'E_FCI_Eh':ef,'E_VQE_Eh':ev,'VQE_minus_FCI_mHa':1000*(ev-ef),
                 'fidelity_VQE_to_FCI':float((psi@exact)**2/(psi@psi)),
                 'FCI_residual_norm_Eh':residual,'stored_FCI_residual_norm_Eh':saved_residual,
                 'stored_FCI_energy_difference_Eh':e_saved-ef,'FCI_spin_square':s2,'integrals_sha256':lock['sha256']}
            rows.append(row);cc.table(folder/'fci_vqe_comparison.csv',rows)
            print('FCI_REFERENCE',task,int(index),'R',row['R_angstrom'],'VQE_gap_mHa',row['VQE_minus_FCI_mHa'],'residual',residual,flush=True)
    write_json(folder/'status.json',{'status':'COMPLETE','points':len(rows),'protocol_sha256':p['protocol_sha256'],
        'reference_protocol_sha256':sha256(folder/'reference_protocol.json')})
    print('ALL_FCI_REFERENCES_COMPLETE',flush=True)


if __name__=='__main__':main()
