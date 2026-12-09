from scipy.optimize import minimize
from optimparallel import minimize_parallel
import atimesb
from atimesb import expm_multiply,csr_matvec_a
import numpy as np
import datetime
import os
import copy
#os.environ['OMP_NUM_THREADS'] = str(24)
from tools import csc_zeros, csc_identity
import multiprocessing as mp
from multiprocessing import Pool

class optimizer:
    ''' VQE Optimization Driver
    '''
    def __init__(self, options=None):
        ''' 
        '''
        self._maxiter = options['opt']['maxiter']
        self._niter_inner = options['opt']['niter_inner']
        self._cgiter = options['opt']['cgiter']
        self._method = options['opt']['method']
        self._tol = options['opt']['tol']
        self._cgtol = options['opt']['cgtol']
        self._opt_func = options['opt']['target_func']
        self._print_level = options['opt']['print']
        self._print_ham = options['ansatz']['print_ham']
        self._vqe_name = options['vqe']['name']
        self._kproduct = options['ops']['k-product']


    def run(self, ansatz, params=None):
        ''' Run VQE Optimization Procedure
        '''
        print("")
        print(" ============================================= ")
        print(" Iteration        Energy           Max Gradient    ")
        ansatz.update()
        if params is None: params = [0]*ansatz.get_nparams_opt()
        import os
        if os.path.exists("params.txt"):
            init_params = np.loadtxt("params.txt")
            params = list(init_params)
        else:
            params = [0]*ansatz.get_nparams_opt()
        #t1 = datetime.datetime.now()
        #result = minimize(ansatz.energy,params,method=self._method,jac=ansatz.gradient,callback=ansatz.callback)
        fun = self.energy
        grad = self.gradient
        self._ham = ansatz.scf._ham
        self._params_group = ansatz._params_group
        self.ref_state = ansatz.ref._state
        self._ops = ansatz._ops
        for i in range(len(self._ops)):
            print(self._ops[i])
        self._nqubit = ansatz.scf._nqubit
        self._params = ansatz._params
        self.pool = ansatz.pool
        self._normalized_wf = ansatz._normalized_wf
        self._iter = 0
        t1 = datetime.datetime.now()
        #result = minimize(fun,params,method=self._method,jac=grad, callback=self.callback)
        result = minimize(fun,params,method=self._method)
        #result = minimize_parallel(fun,params,jac=grad, callback=self.callback)
        #result = minimize_parallel(fun, params, callback=self.callback)
        t2 = datetime.datetime.now()
        if ansatz._niter > 9:
            print("\n %4i  %20.10f        %10.1e" %(ansatz._niter,self._energy,ansatz._max_grad))
        converged = self.check_converged(ansatz,result)
        self.print_info(ansatz,result)
        ansatz._energy = self._energy

        print("t1 :", t1)
        print("t2 :", t2)
        print("t2 - t1 :", t2 - t1, flush=True)
        return ansatz

    def callback(self, parameters):
        if self._iter % 50 == 0:
            e = self.energy(parameters)
            print(f"iter {self._iter} energy :", e, flush=True)
            #print("params", parameters)
            np.savetxt(f"params_{self._iter}.txt", parameters)
        self._iter += 1

   # def energy(self,parameters):
   #     v = self.state(parameters)
   #     E = atimesb.expect_value(v,v,self._ham)
   #     return E.real

    def energy(self, parameters):
        v = self.state(parameters)
        E = atimesb.expect_value(v,v,self._ham)
        if not self._normalized_wf:
            E = E/v.conj().T.dot(v)[0,0]
        assert(np.isclose(E.imag,0))
        self._energy = E.real
        return E.real

    def state(self,parameters):
        params= self.parse_params(parameters)
        if self._params_group[0][1]: #[[0,True,'REF'],[nops,False,'UCC']]
            v = self.ref_state
        else:
            v = self.state(params[0])
        #print('len(params)', len(params))
        #print(params)
        for i in range(1, len(params)):
            v = self.transform(v, self._ops[i], params[i], self._params_group[i][2])
        return v

    def parse_params(self, parameters):
        ''' Fold 1-dimensional Array into 2-dimensional Array
        '''
        ioff = 0; params = self._params
        #print("self._params_group", self._params_group)
        for i in range(0,len(self._params_group)):
            itype = self._params_group[i]
            if not itype[1]:
                params[i] = parameters[ioff:ioff+itype[0]]
                ioff += itype[0]

        assert(ioff==len(parameters))
        return params

    def transform(self, v, ops, params, method, ireversed=False):
        method = method.upper()
        if method == 'UCC':
            #print('len(params)', len(params))
            #print(params)
            if self._vqe_name == 'kupccgsd-vqe':
                kkk = self._kproduct
                assert(len(params) % kkk == 0)
                nops_ = int(len(params) / kkk)
                for k in range(kkk):
                    T = csc_zeros(self._nqubit)
                    for i in range(k*nops_,(k+1)*nops_):
                        T +=params[i]*self.pool.ops_mat(ops[i])
                    v = expm_multiply(T, v)
            else:
                T = csc_zeros(self._nqubit)
                for i in range(0, len(params)):
                    T += params[i]*self.pool.ops_mat(ops[i])
                v = expm_multiply(T, v)  
        return v

    def get_HSv(self, parameters):
        '''
        '''
        bra = []; ket = []; overlap = []; 
        v = self.state(parameters)
        Hv = csr_matvec_a(self._ham, v)

        params= self.parse_params(parameters)
        bra.insert(0,Hv)
        if not self._normalized_wf: overlap.insert(0,v)
        for i in reversed(range(1, len(params))):
            params0 = (-1.0)*np.asarray(params[i])
            Hv = self.transform(Hv, self._ops[i], params0, self._params_group[i][2], True)
            bra.insert(0,Hv)
            if not self._normalized_wf:
                v = self.transform(v, self._ops[i], params0, self._params_group[i][2], True)
                overlap.insert(0,v)
        
        if self._params_group[0][1]:
            v0 = self.ref_state
        else:
            v0 = self.state(params[0])

        ket.append(v0)
        for i in range(1, len(params)):
            v0 = self.transform(v0, self._ops[i], params[i], self._params_group[i][2])
            ket.append(v0)
         
        return bra, ket, overlap

    def gradient(self,parameters):
        '''
        '''
        Grad0 = []; ioff = 0
        E = self.energy(parameters)
        v = self.state(parameters)
        S = v.conj().T.dot(v)[0,0]
        assert(np.isclose(S.imag,0))
        S = S.real

        bra, ket, v0 = self.get_HSv(parameters)

        params = self.parse_params(parameters)
        for i in range(0,len(params)):
            if not self._params_group[i][1]:
                method = self._params_group[i][2].upper()
                nparams = self._params_group[i][0]
                Grad = self.gradient_ucc_parallel(parameters,ioff,ioff+nparams)
                ioff += nparams
                for i in range(len(Grad)):
                    if not self._normalized_wf:
                        Grad[i] = (Grad[i]-E*Ovlp[i])/S
                    Grad0.append(Grad[i])

        Grad = np.asarray(Grad0)
        self._max_grad = np.max(np.abs(Grad))

        return np.asarray(Grad)

    def gradient_ucc(self,parameters,ibeg,iend):
        '''
        '''
        Grad = []
        _eps = 1e-8
        for i in range(ibeg,iend):
            params1 = copy.deepcopy(parameters)
            params1[i] = params1[i] + _eps
            e1 = self.energy(params1)
            params1[i] = params1[i] - _eps*2
            e2 = self.energy(params1)
            Grad.append((e1-e2)/(_eps*2))

        Grad = np.asarray(Grad)
        return Grad

    def gradient_ucc_parallel(self,parameters,ibeg,iend):
        '''
        '''
        Grad = []
        result = []
        _eps = 1e-8
        pool = Pool()
        for i in range(ibeg,iend):
            result.append(pool.apply_async(self.gradient_afun, args=(parameters,i,_eps)))
        pool.close()
        pool.join()
        for res in result:
            Grad.append(res.get())
        Grad = np.asarray(Grad)
        return Grad
    
    def gradient_afun(self,parameters,index,eps):
        i = index
        params1 = copy.deepcopy(parameters)
        params1[i] = params1[i] + eps
        e1 = self.energy(params1)
        params1[i] = params1[i] - eps*2
        e2 = self.energy(params1)
        return (e1-e2)/(eps*2)

    def check_converged(self, ansatz, result):
        ''' Check convergence of VQE optimizaiton procedure
        '''
        converged = False
        Energy = self.energy(result['x'])
        if result['nit']==0:
            print(" Can't lower energy!")
            converged = True
        
        v = self.state(result['x'])
        Hv = ansatz.scf._ham.dot(v)
        S = v.conj().T.dot(v)[0,0].real
        H2 = Hv.conj().T.dot(Hv)[0,0].real/S
        E2 = (Hv.conj().T.dot(v)[0,0].real)**2/S**2
        S2 = v.conj().T.dot(ansatz.scf._s2.dot(v))[0,0].real
        Hv = ansatz.scf._ham_bare.dot(v)
        Energy_bare = Hv.conj().T.dot(v)[0,0].real/S
        deltaH = np.sqrt(np.abs(H2-E2))
        Hv = ansatz.scf._ham_bare.dot(v)
        H2 = Hv.conj().T.dot(Hv)[0,0].real/S
        E2 = (Hv.conj().T.dot(v)[0,0].real)**2/S**2
        deltaH2 = np.sqrt(np.abs(H2-E2))

        error = 0
        if self._opt_func.upper() == 'VAR':
            if deltaH < self._tol:
                converged = True
            error = deltaH / self._tol
        elif self._opt_func.upper() == 'GMAX':
            if ansatz._max_res_grad < self._tol:
                converged = True
            error = ansatz._max_res_grad / self._tol
        elif self._opt_func.upper() == 'GNORM':
            if ansatz._norm_res_grad < self._tol:
                converged = True
            error = ansatz._norm_res_grad / self._tol
        else:
            print(' Target function to be optimized should be VAR or GRAD')
            exit()

        print(' delta Penalty H               = %12.8f' %deltaH)
        print(' delta H                       = %12.8f' %deltaH2)
        print(' max of residual gradient      = %12.8f' %ansatz._max_res_grad)
        print(' norm of residual gradient     = %12.8f' %ansatz._norm_res_grad)
        print(' Penalty Energy                = %12.8f' %Energy)
        print(' Energy                        = %12.8f' %Energy_bare)
        print(' S**2                          = %12.8f' %S2)
        
        return converged, error

    def print_info(self,ansatz,result):
        '''
        '''
        v = self.state(result['x'])
        s2 = v.conj().T.dot(ansatz.scf._s2.dot(v))[0,0].real
        overlap = v.conj().T.dot(v)[0,0].real
        s2 = s2/overlap
        deltaE = self._energy-ansatz.scf._ref_energy[0]
       
        #grad = ansatz.residual_gradient(result['x'],1)
        print(" ********************************************* ")
        print("                                               ")
        print(' %s converged with %8d (%8d opt) parameters' %(ansatz._name,ansatz.get_nparams(),ansatz.get_nparams_opt()))
        print(' Converged %s Energy: %16.10f  ||  <S2>: %8.6f' %(ansatz._name, self._energy, s2))
        print(' Error of Energy (E-E_fci): %20.10e (%20.10e)' %(deltaE,deltaE*627.503) ) 
        if self._print_level > 1:
            print(result['x'])
            for i in range(len(ansatz._ops)):
                print(i,ansatz._ops[i])


class ioptimizer(optimizer):
     ''' Iterative VQE Optimization Driver
     '''
     def run(self, ansatz, params=None):
        ''' Run Iterative VQE Optimization Procedure
        '''
        if params is None: 
            if ansatz.get_nparams_opt() == 0:
                params = []
            else:
                params = ansatz._params
        params = np.asarray(params).flatten()

        options = {'gtol':self._cgtol, 'disp':False, 'maxiter':self._cgiter}
        # Iterative VQE procedure
        error = 100
        print('\n\n Begin Iterative VQE Optimization Procedure')
        for niter in range(self._maxiter):
            print(" ********************************************* ")
            print("              VQE Iteration %4d              " %niter)
            print(" ")
            params = ansatz.update(params, niter)
            if (niter+1)%self._niter_inner == 0 or error < 2.0:
                options['gtol'] = self._cgtol
            else:
                options['gtol'] = 1e-3
            print(" Iteration        Energy           Max Gradient    ")
            result = minimize(ansatz.energy, params, method=self._method, jac=ansatz.gradient,
                              options=options, callback=ansatz.callback)
            if ansatz._niter > 4:
                print("\n %4i  %20.10f        %10.1e" %(ansatz._niter,self._energy,ansatz._max_grad))
            params = result['x']
            converged, error = self.check_converged(ansatz,result)
            if self._print_ham > 0:
                print(' Number of  Hamiltonian terms  = %12d'   %(ansatz.get_number_of_hamiltonian_terms(result['x'])))
            if converged:
                self.print_info(ansatz,result)
                break
            print(" ")
            print(" ")

        if not converged:
            print('Maximum number of iterations %4d is approached!!!' %self._maxiter)
            self.print_info(ansatz, result)

        return ansatz

