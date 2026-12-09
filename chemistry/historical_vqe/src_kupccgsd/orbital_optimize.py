import numpy as np
import scipy
from functools import reduce

from pyscf import gto, scf, mcscf, mp, cc, ci, adc, fci, mrpt

from set_options import set_options
from tools import *
from scf_from_pyscf import PySCF
from algorithms import run_vqe


def SVD_Compress(mol, options):
    ''' Construct split virtual orbitals
    '''
    large_basis = mol.basis
    small_basis = options['oo']['basis']
    n_frzn_occ = options['scf']['ncore']

    # Mol and SCF for the large basis set
    print('\nSCF with large basis set')
    mol_large = gto.M(atom=mol.atom, basis=large_basis)
    mf_large = scf.RHF(mol_large).run()
    n_bas_large = mol_large.nao_nr()
    n_a, n_b = mol_large.nelec

    if options['oo']['type'].lower() != 'svo':
        new_orbitals = np.copy(mf_large.mo_coeff)
        return new_orbitals

    print('\nSCF with small basis set')
    mol_small = gto.M(atom=mol.atom, basis=small_basis)
    mf_small = scf.RHF(mol_small).run()
    n_bas_small = mol_small.nao_nr()

    n_orb_large = n_bas_large
    n_orb_small = n_bas_small

    atm3, bas3, env3 = gto.conc_env(mol_large._atm, mol_large._bas, mol_large._env,
                                    mol_small._atm, mol_small._bas, mol_small._env)
    S_TOT = gto.moleintor.getints('int1e_ovlp_sph', atm3, bas3, env3)

    # Overlap between small and big basis set
    S12 = S_TOT[n_bas_large:n_bas_small+n_bas_large, 0:n_bas_large]
    # Overlap in molecular orbital representation
    C_tmp = np.copy(mf_small.mo_coeff[:, n_a:n_orb_small])
    tmp = np.matmul(C_tmp.transpose(), S12)
    tmp2 = np.matmul(tmp, mf_large.mo_coeff[:, n_a:n_orb_large])
    # SVD S = U s V^H (vh = V^H)
    u, s, vh = np.linalg.svd(tmp2, full_matrices=True)
    # Split virtual orbitals \phi = \phi V
    C_tmp = np.copy(mf_large.mo_coeff[:,n_a:n_orb_large])
    C2 = np.matmul(C_tmp, vh.transpose().conj())
    # Update virtual orbitals
    new_orbitals = np.copy(mf_large.mo_coeff)
    new_orbitals[:,n_a:] = C2[:,:]

    # Canonalize the virtual orbitals except for the SVO part
    C_vir = np.copy(new_orbitals[:,n_orb_small:])
    C_tmp = np.zeros(shape=(n_bas_large,n_orb_large-n_orb_small))
    FAO = mf_large.get_fock()
    f1 = reduce(np.dot, (C_vir.conj().T, FAO, C_vir))
    e, c = scipy.linalg.eigh(f1)
    #print(e)
    C_tmp = np.dot(C_vir, c)
    new_orbitals[:,n_orb_small:]=C_tmp[:,:]
    
    frozen = []
    for i in range(n_orb_small, n_orb_large):
        frozen.append(i)

    return frozen, new_orbitals

# there are two possibilities to evalulate the contribution form the virmo_buff 
# 1. negelet the coupling between virmo_prim, virmo_buff in the MP2 or CC calculations.
# 2. include the coupling between virmo_prim, virmo_buff in the MP2 or CC calculations.
# in the case 2, we have to extract correlation energies which have been computed at the 
# FCI level, then substract it from the total CC or MP2 energies.
# The following to subroutine is to compute the energies which have been computed at the 
# FCI levels. 
def energy_from_neglected_vir(cc0, nn, t1=None, t2=None, eris=None):
    '''RCCSD correlation energy'''
    if t1 is None: t1 = cc0.t1[:,:nn]
    if t2 is None: t2 = cc0.t2[:,:,:nn,:nn]
    if eris is None: eris = cc0.ao2mo()

    nocc, nvir = t1.shape
    fock = eris.fock
    #print(fock)
    e = 2*np.einsum('ia,ia', fock[:nocc,nocc:nocc+nn], t1)
    tau = np.einsum('ia,jb->ijab',t1,t1)
    tau += t2
    eris_ovov = np.asarray(eris.ovov[:,:nn,:,:nn])
    e += 2*np.einsum('ijab,iajb', tau, eris_ovov)
    e +=  -np.einsum('ijab,ibja', tau, eris_ovov)
    if abs(e.imag) > 1e-4:
        logger.warn(cc0, 'Non-zero imaginary part found in RCCSD energy %s', e)
    return e.real


def energy_from_neglected_vir_mp(mp, mm, nn, t2=None, eris=None):
    '''MP2 energy'''
    if t2 is None: t2=mp.t2
    if eris is None: eris=mp.ao2mo()
    nocc, nvir = t2.shape[1:3]
    t2_new = t2[mm:,mm:,:nn,:nn]
    eris_ovov = np.asarray(eris.ovov).reshape(nocc,nvir,nocc,nvir)
    eris_new  = eris_ovov[mm:,:nn,mm:,:nn]
    emp2  = np.einsum('ijab,iajb', t2_new, eris_new) * 2
    emp2 -= np.einsum('ijab,ibja', t2_new, eris_new)
    return emp2.real


def vqe_oo(mol, options, nvir_act=None):
    ''' VQE with optimized orbitals
    '''
    options = set_options(options)
    ncore = options['scf']['ncore']
    nmo = mol.nao_nr()
    n_a, n_b = mol.nelec
    nocc = n_a - ncore
    nvir = nmo - n_a 
    if nvir_act is None:
        nvir_act = nvir

    oo_type = options['oo']['type'].lower()
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf = mf.run()
    if oo_type=='fno':
        # frozen natural orbital from MP2
        pt = mp.mp2.MP2(mf).set(verbose=0).run()
        frozen_vir, no_coeff = pt.make_fno(nvir_act=nvir_act)
    elif oo_type=='svo':
        # split virtual orbital
        frozen_vir, no_coeff = SVD_Compress(mol, options) 
    else:
        # canonical Hartree-Fock orbital
        no_coeff = np.copy(mf.mo_coeff)
        frozen_vir = []
        for i in range(n_a+nvir_act, nmo):
            frozen_vir.append(i)

    nvir = nvir - len(frozen_vir)
    ncas = nocc + nvir
    if ncas != options['scf']['ncas']:
        print('Warning: input ncas %4d is not consistent with ncas %4d ' %(options['scf']['ncas'],ncas))
        print('nmo: %4d, ncore: %4d, nvir_act: %4d' %(nmo, ncore, nvir_act))
    options['scf']['ncas'] = ncas

    ecasci = diag(mol, options, no_coeff)
    #e = 0

    mf.mo_coeff = np.copy(no_coeff)
    ecaspt2 = casci_nevpt2(mf, ncas, nocc*2)
    #ecaspt2 = 0


    method = options['oo']['low_level']
    E_corr, E_corr2, E_ll = energy_correct2(mol, ncore, frozen_vir, no_coeff, method)
    #mycc = cc.ccsd.CCSD(mf, frozen=ncore, mo_coeff=no_coeff).set(verbose=0).run() #avoid DF
    #E_corr = energy_from_neglected_vir(mycc, nvir)
    #E_corr = e + mycc.e_corr-E_corr
    e1 = ecasci + E_corr
    e2 = ecasci + E_corr2

    #return e, E_corr, E_corr2
    
    if options['oo']['ref_energy']:
        if (nmo-ncore)>20: 
            E_ref = fci_from_dmrg(mf, nmo-ncore, nocc*2)
        else: 
            E_ref = fci_from_casci(mol, ncore, nmo-ncore)
    else:
        E_ref = 0

    print('*******************************************************'    )
    print('                   VQE Information                     '    )
    print('                                                       '    )
    print('          Type of secondary basis    :          ', oo_type  )
    print('          Number of basis sets       :%15i      ' %nmo      )
    print('          Number of active orbitals  :%15i      ' %ncas     )
    print('          Number of active electron  :%15i      ' %(nocc*2) )
    print('          SCF energy                 :%15.8f    ' %mf.e_tot )
    print('          VQE energy                 :%15.8f    ' %ecasci   )
    print('          CASPT2 energy              :%15.8f    ' %ecaspt2  )
    print('          %s energy                :%15.8f    ' %(method.upper(),E_ll)     )
    print('          FCI after %s correction1 :%15.8f    ' %(method.upper(),e1)       )
    print('          FCI after %s correction2 :%15.8f    ' %(method.upper(),e2)       )
    print('          Reference energy           :%15.8f    ' %E_ref    )
    print('*******************************************************'    )
    print('\n')


def casci_nevpt2(hf, ncas, nelec):
    ''' First CASCI then NEVPT2
    '''
    mc = mcscf.CASCI(hf, ncas, nelec)
    mc.canonicalization = False
    mc.fcisolver.conv_tol = 1e-14
    e0 = mc.kernel()[0]
    #mc.verbose = 4
    e = mrpt.NEVPT(mc).kernel()
    return e + e0


def diag(mol, options, mo_coeff=None):
    ''' FCI solver
    '''
    ncore = options['scf']['ncore']
    ncas = options['scf']['ncas']
    method = options['oo']['diag']
    n_a, n_b = mol.nelec   # number of alpha and beta orbitals
    noa = n_a - ncore     # number of active occupied orbitals 
    nob = n_b - ncore     # number of active occupied orbitals 

    E_nuc, h, g = integrals_act(mol, ncore, ncas, mo_coeff=mo_coeff)

    if method=='hci':
        cisolver = fci.SCI()
        #cisolver.ci_coeff_cutoff=1e-4
        #cisolver.select_cutoff=1e-4
        cisolver.conv_tol=1e-9
        e, civec = cisolver.kernel(h, g, ncas, (noa,nob), verbose=0)
        e += E_nuc
    elif method=='casci':
        e0, fcivec = fci.direct_spin1.kernel(h, g, ncas, (noa,nob), nroots=2,
                                    max_space=30, max_cycle=100)
        e = e0[0] + E_nuc
    elif method=='vqe':
        scf = PySCF(mol, options)
        scf._Enuc = E_nuc
        scf.run(h, g)
        ansatz = run_vqe(scf, options)
        e = ansatz._energy
    else:
        print('Only hci and vqe solver are supported!!!')
        exit()

    return e




















def ccsd_correct1(self):
    '''
    '''
    #froze core MOs
    n_frzn_occ = self._n_frzn_occ
    frozen_orb = []
    for i in range(n_frzn_occ):
        frozen_orb.append(i)
    #frozen virtual MOs which have been computed by FCI@
    for i in range(self._n_a_large, self._n_orb_small):
        frozen_orb.append(i)

    #compute the CCSD with frozen virtual MOs!
    mf = self._scf_large
    mf.mo_coeff[:,n_frzn_occ:] = np.copy(self._svo)
    if self._correct_method.lower()=='mp2':
        # perform MP2
        mymp = mp.MP2(mf)
        mymp.set(frozen = frozen_vir).run()
        E_corr = mymp.e_corr
    else:
        #perfrom CCSD
        mycc = cc.CCSD(mf)
        mycc.set(frozen = frozen_vir).run()
        E_corr = mycc.e_corr

    return E_corr

def energy_correct2(mol, n_frzn_occ, frozen_vir, mo_coeff, method):
    ''' consider the coupling between virmo_prim and virmo_buff
    '''
    mf = scf.RHF(mol).run() 
    mf.mo_coeff = np.copy(mo_coeff)
    if method=='mp2':
        mycc = mp.MP2(mf)
    elif method=='ccsd':
        mycc = cc.CCSD(mf)
    elif method=='cisd':
        mycc = ci.CISD(mf)
    #elif method=='adc2':
    #    mycc = adc.ADC(mf)
    #mycc.set(frozen=n_frzn_occ).run()
    mycc.run()
    E_ccsd = mycc.e_tot
    E_corr_large = mycc.e_corr

    n_a, n_b = mol.nelec   # number of alpha and beta orbitals
    nmo = mo_coeff.shape[1]
    nvir = nmo - n_a
    n_frozen_vir = len(frozen_vir)
    nn = nvir - n_frozen_vir
    if method=='mp2':
        E_corr = energy_from_neglected_vir_mp(mycc, n_frzn_occ, nn, t2=mycc.t2, eris=mycc.ao2mo())
    elif method=='ccsd':
        E_corr = energy_from_neglected_vir(mycc, nn, t1=None, t2=None, eris=None)
    #elif method=='adc2':
    #    E_corr = 0

    frozen_occ = []
    nmo = mo_coeff.shape[1]
    for i in range(n_frzn_occ):
        frozen_occ.append(i)
    for i in frozen_vir:
        frozen_occ.append(i)
    mycc.set(frozen=frozen_occ).run()
    E_corr_small = mycc.e_corr

    return E_corr_large-E_corr_small, E_corr_large-E_corr, E_ccsd 



