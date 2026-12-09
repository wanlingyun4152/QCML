
import numpy as np
import scipy
from scipy.linalg import expm
import openfermion

import pyscf_helper
import vqe_methods
from tVQE import expm_multiply_parallel
from rdm import one_RDM
import operator_pools
from scipy.fftpack import  fft, ifft, fftfreq, fftshift

def Mij(dv):
    n_par = len(dv)
    M = np.zeros((n_par,n_par))
    for i in range(n_par):
        for j in range(n_par):
            M[i,j] = dv[i].conj().T.dot(dv[j])[0,0].real
    return M 

def Vi(dv,u):
    n_par = len(dv)
    V = np.zeros((n_par))
    for i in range(n_par):
        V[i] = u.conj().T.dot(dv[i])[0,0].imag
    return V

def update_params(M,V,parameters,dt):
    #dtheta = scipy.linalg.solve(M,V)
    U,s,Vh = scipy.linalg.svd(M)
    s = np.diag(s)
    for i in range(M.shape[0]):
        if abs(s[i][i])>1e-15:
            s[i][i] = 1.0/s[i][i]
    Minv = U.dot(s.dot(Vh))
    dtheta = np.dot(Minv,V)
    print(dtheta)
    parameters = parameters + dtheta*dt
    return parameters

def get_sparse_dipole(dp,direction):
    fermi_op = openfermion.FermionOperator()
    for p in range(dp.shape[1]):
        pa = 2*p 
        pb = 2*p+1 
        for q in range(dp.shape[2]):
            qa = 2*q 
            qb = 2*q+1 
            fermi_op += openfermion.FermionOperator(((pa,1),(qa,0)), dp[direction-1,p,q])
            fermi_op += openfermion.FermionOperator(((pb,1),(qb,0)), dp[direction-1,p,q])
    return(openfermion.linalg.get_sparse_operator(fermi_op))

def dynamics(geometry,charge,spin,basis,dt,nstep,direction,E,method):

    [n_orb, n_a, n_b, h, g, mol, E_nuc, E_scf, C, S, dp] = pyscf_helper.init(geometry,charge,spin,basis)
    sq_ham = pyscf_helper.SQ_Hamiltonian()
    sq_ham.init(h, g, C, S)
    fermi_ham  = sq_ham.export_FermionOperator()

    hamiltonian = openfermion.linalg.get_sparse_operator(fermi_ham)
    occupied_list = []
    for i in range(n_a):
        occupied_list.append(i*2)
    for i in range(n_b):
        occupied_list.append(i*2+1)

    s2 = vqe_methods.Make_S2(n_orb)
    [e,v] = scipy.sparse.linalg.eigsh(hamiltonian.real,15,which='SA')
    #[e,v] = scipy.sparse.linalg.eigsh(hamiltonian.real+2.0*s2,6,which='SA')
    for ei in range(len(e)):
        S2 = v[:,ei].conj().T.dot(s2.dot(v[:,ei]))
        print(" State %4i: %12.8f au  <S2>: %12.8f" %(ei,e[ei],S2))

    print(" Build reference state with %4i alpha and %4i beta electrons" %(n_a,n_b), occupied_list)
    theta = 1
    reference_ket = scipy.sparse.csc_matrix(openfermion.jw_configuration_state(occupied_list, 2*n_orb)).transpose()
    pool = operator_pools.singlet_GSD()
    pool.init(n_orb, n_occ_a=n_a, n_occ_b=n_b, n_vir_a=n_orb-n_a, n_vir_b=n_orb-n_b,is_complex=True)
    pool.generate_SparseMatrix()

    [e,v,params,ansatz_mat] = vqe_methods.adapt_vqe3(fermi_ham, pool, reference_ket, theta_thresh=1e-15)

    ansatz_mat = []
    #params = [0,0,0,0]
    #ansatz_mat.append(pool.spmat_ops[0])
    #ansatz_mat.append(pool.spmat_ops[1])
    #ansatz_mat.append(pool.spmat_ops[3])
    #ansatz_mat.append(pool.spmat_ops[2])
    pool = operator_pools.singlet_GSD_imag()
    pool.init(n_orb, n_occ_a=n_a, n_occ_b=n_b, n_vir_a=n_orb-n_a, n_vir_b=n_orb-n_b,is_complex=True)
    pool.generate_SparseMatrix()
    list1 = []
    kets = []
    for i in range(pool.n_ops):
        ket = pool.spmat_ops[i].dot(v)
        ovlp0 = abs(ket.conj().T.dot(ket)[0,0])
        if ovlp0>1e-8:
            ket = ket/np.sqrt(ovlp0)
            addto = True
            for ket0 in kets:
                if abs(ket.conj().T.dot(ket0)[0,0])>0.9:
                    print(abs(ket.conj().T.dot(ket0)[0,0]))
                    addto = False
            if addto:
                ansatz_mat.append(pool.spmat_ops[i])
                kets.append(ket)
                list1.append(i)
    H = np.zeros((len(list1),len(list1)),dtype=np.complex_)
    S = np.zeros((len(list1),len(list1)),dtype=np.complex_)
    for i in list1:
        for j in list1:
            ket = -1j*pool.spmat_ops[i].dot(v)
            bra = -1j*pool.spmat_ops[j].dot(v)
            H[i,j] = bra.conj().T.dot(hamiltonian.dot(ket))[0,0]
            S[i,j] = bra.conj().T.dot(ket)[0,0]
    #for i in list1:
    #        ket = -1j*pool.spmat_ops[i].dot(v)
    #        H[i,len(list1)] = ket.conj().T.dot(hamiltonian.dot(v))[0,0]
    #        H[len(list1),i] = v.conj().T.dot(hamiltonian.dot(ket))[0,0]
    #        S[i,len(list1)] = ket.conj().T.dot(v)[0,0]
    #        S[len(list1),i] = v.conj().T.dot(ket)[0,0]
    #H[len(list1),len(list1)] = e
    #S[len(list1),len(list1)] = 1
    #print(scipy.linalg.eigvals(S))
    #print(H)
    #print(S)
    D, V = scipy.linalg.eig(H,S)
    #print(V.conj().T.dot(H.dot(V)))
    #print(V.conj().T.dot(S.dot(V)))
    #print(V.conj().T.dot(V))
    #print("State Energy: ", D[0:3])  
    #print(e)
    ansatz_mat0 = []
    for i in range(len(list1)):
        ansatz_mat0.append(ansatz_mat[0]*V[0,i]+ansatz_mat[1]*V[1,i]+ansatz_mat[2]*V[2,i])
    H = np.zeros((len(list1),len(list1)),dtype=np.complex_)
    S = np.zeros((len(list1),len(list1)),dtype=np.complex_)
    for i in list1:
        for j in list1:
            ket = -1j*ansatz_mat0[i].dot(v)
            bra = -1j*ansatz_mat0[j].dot(v)
            H[i,j] = bra.conj().T.dot(hamiltonian.dot(ket))[0,0]
            S[i,j] = bra.conj().T.dot(ket)[0,0]
    psi=[]
    for i in range(len(list1)):
        ket = -1j*ansatz_mat0[i].dot(v)/np.sqrt(S[i,i])
        psi.append(ket)
        print(ket.conj().T.dot(v)[0,0])
        ansatz_mat0[i] = -1j*ket*(ket.conj().T)
    for i in list1:
        for j in list1:
            H[i,j] = psi[j].conj().T.dot(hamiltonian.dot(psi[i]))[0,0]
            S[i,j] = psi[j].conj().T.dot(psi[i])[0,0]
    print(H)
    print(S)
    #print(list1)
    #ansatz_mat = []
    #list1 = []
    #for i in range(pool.n_ops):
    #    if i==0:
    #        list1.append(i)
    #    else:
    #        for j in list1:
    #           addto = True
    #           if pool.fermi_ops[i]==pool.fermi_ops[j]:
    #               addto = False
    #        if addto:
    #            list1.append(i)
    #for i in list1:
    #    ansatz_mat.append(pool.spmat_ops[i])
    print(list1)
    params=[0]*len(ansatz_mat)

    #ansatz = adapt(psi[0],ansatz_mat0)
    ansatz = adapt(v,ansatz_mat)

    E = 1
    t0 = 200
    a = 50
    omega = 1.0 
    r = np.zeros((3,))
    mu = np.zeros((3,2*n_orb,2*n_orb))
    for p in range(n_orb):
        pa = 2*p
        pb = 2*p+1
        for q  in range(n_orb):
            qa = 2*q
            qb = 2*q+1
            mu[0,pa,qa] = dp[0,p,q]
            mu[0,pb,qb] = dp[0,p,q]
            mu[1,pa,qa] = dp[1,p,q]
            mu[1,pb,qb] = dp[1,p,q]
            mu[2,pa,qa] = dp[2,p,q]
            mu[2,pb,qb] = dp[2,p,q]

    dp_mat = get_sparse_dipole(dp,direction) 
    dipole = []
    #ket = v

    hamiltonian0 = hamiltonian + E*dp_mat
    ket = expm_multiply_parallel(-1j*hamiltonian0*dt, psi[0])
    for i in range(len(list1)):
        psi0 = 1j*ansatz_mat0[i].dot(ket)
        print(ket.conj().T.dot(psi[i])[0,0], psi0.conj().T.dot(hamiltonian.dot(psi0))[0,0]/psi0.conj().T.dot(psi0)[0,0])
        
    #ansatz = adapt(ket,ansatz_mat0)
    ansatz = adapt(ket,ansatz_mat0)
    spec=np.zeros((10000,),dtype=np.complex_)
    print("===================================")
    print("==============Dynamics=============")
    print("===================================")
    for i in range(nstep):
        #Et = E*np.exp(-(i*dt-t0)*(i*dt-t0)/(2*a*a))*np.exp(1j*i*omega*dt)
        if i==0:
            Et = E
        else:
            Et = 0
        #hamiltonian0 = hamiltonian + Et*dp_mat
        #hamiltonian0 = hamiltonian
 
        if method==0:
            # variational time evolution
            ket = ansatz.prepare_state(params)
            E0 = ket.conj().T.dot(hamiltonian.dot(ket))[0,0]
            u = hamiltonian.dot(ket)
            dv = ansatz.dpsi(params)
            #for i in range(len(list1)):
            #    psi0 = 1j*ansatz_mat0[i].dot(ket)
            #    print(ket.conj().T.dot(psi[i])[0,0], psi0.conj().T.dot(hamiltonian.dot(psi0))[0,0]/psi0.conj().T.dot(psi0)[0,0])
            #for i in range(len(list1)):
            #    print(ket.conj().T.dot(hamiltonian.dot(dv[i]))[0,0]/ket.conj().T.dot(dv[i])[0,0],  
            #            dv[i].conj().T.dot(hamiltonian.dot(dv[i]))[0,0]/dv[i].conj().T.dot(dv[i])[0,0])  
            M = Mij(dv)
            V = Vi(dv,u)
            print(M,V)
            params = update_params(M,V,params,dt)
            print(params)
        else: 
            # exact time evoluation
            E0 = ket.conj().T.dot(hamiltonian.dot(ket))[0,0]
            ket = expm_multiply_parallel(-1j*hamiltonian0*dt, ket)

        RDM1 = one_RDM(ket,n_orb,2*n_orb)
        if i>=0:
            dipole.append(np.einsum('xij,ji->x',mu,RDM1)[2].real)
            r = np.einsum('xij,ji->x',mu,RDM1)
            print(i+1,r[0].real,r[1].real,r[2].real,E0.real)
            #for m in range(3000):
            #    spec[m] = spec[m] + (m+1)*2/3000*np.exp(1j*((m+1)/3000)*2*dt*(i+1))*(r[2].real)*np.exp(-(dt*(i+1))*(dt*(i+1))*0.02)

    #for i in range(3000):
    #    print(i+1,spec[i].imag)
    xx = np.array(dipole)
    fx = fft(xx-np.average(xx))
    fx_max = np.max(np.abs(fx))
    kk = np.nonzero(np.abs(fx)>(fx_max-0.001))
    omega=33.35640951981521 * 1E3 * fftfreq(nstep, 0.002418)*4.5563*1e-6
    print("excitation energy = %f" %(kk[0][0]*omega[1]))
    return dipole

class adapt:

    def __init__(self,_ref,_G):
        self.ref = _ref
        self.G = _G
        self.hilb_dim = self.G[0].shape[0]

    def prepare_state(self,parameters):
        """ 
        Prepare state:
        exp{A1}exp{A2}exp{A3}...exp{An}|ref>
        """
        new_state = self.ref * 1.0
        for k in reversed(range(0, len(parameters))):
            new_state = expm_multiply_parallel((parameters[k]*self.G[k]), new_state)
        return new_state

    def dpsi(self,parameters):
        """ 
        """
        dket = []
        for i in range(0,len(parameters)):
            ket = self.ref * 1.0
            for k in reversed(range(0, len(parameters))):
                ket = expm_multiply_parallel((parameters[k]*self.G[k]), ket)
                if i==k:
                    ket = self.G[k].dot(ket)
            dket.append(ket)
        return dket
