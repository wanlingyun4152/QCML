from scipy.optimize import minimize
import numpy as np
import datetime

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


    def run(self, ansatz, params=None):
        ''' Run VQE Optimization Procedure
        '''
        print("")
        print(" ============================================= ")
        print(" Iteration        Energy           Max Gradient    ")
        ansatz.update()
        if params is None: params = [1]*ansatz.get_nparams_opt()
        #import os
        #if os.path.exists("params.txt"):
        #    init_params = np.loadtxt("params.txt")
        #    params = list(init_params)
        #else:
        #    params = [0]*ansatz.get_nparams_opt()
        #    #params = list(np.random.uniform(
        #    #                - np.pi, np.pi, ansatz.get_nparams_opt()))
        t1 = datetime.datetime.now()
        result = minimize(ansatz.energy,params,method=self._method,jac=ansatz.gradient,callback=ansatz.callback, options={'maxiter':0})
        t2 = datetime.datetime.now()
        if ansatz._niter > 9:
            print("\n %4i  %20.10f        %10.1e" %(ansatz._niter,ansatz._energy,ansatz._max_grad))
        converged = self.check_converged(ansatz,result)
        self.print_info(ansatz,result)

        print("t1 :", t1)
        print("t2 :", t2)
        print("t2 - t1 :", t2 - t1, flush=True)
        return ansatz

            
    def check_converged(self, ansatz, result):
        ''' Check convergence of VQE optimizaiton procedure
        '''
        converged = False
        Energy = ansatz.energy(result['x'])
        if result['nit']==0:
            print(" Can't lower energy!")
            converged = True
        
        v = ansatz.state(result['x'])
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
        v = ansatz.state(result['x'])
        s2 = v.conj().T.dot(ansatz.scf._s2.dot(v))[0,0].real
        overlap = v.conj().T.dot(v)[0,0].real
        s2 = s2/overlap
        deltaE = ansatz._energy-ansatz.scf._ref_energy[0]
       
        #grad = ansatz.residual_gradient(result['x'],1)
        print(" ********************************************* ")
        print("                                               ")
        print(' %s converged with %8d (%8d opt) parameters' %(ansatz._name,ansatz.get_nparams(),ansatz.get_nparams_opt()))
        print(' Converged %s Energy: %16.10f  ||  <S2>: %8.6f' %(ansatz._name, ansatz._energy, s2))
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
                print("\n %4i  %20.10f        %10.1e" %(ansatz._niter,ansatz._energy,ansatz._max_grad))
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

