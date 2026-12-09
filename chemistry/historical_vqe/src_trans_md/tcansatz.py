from iansatz import iAnsatz
from atimesb import *
from rdm import ACSE
import copy as cp
import numpy as np
from fermion_operator import FermionOps

class TCAnsatz(iAnsatz):
    ''' Transcorrelated Iterative Wave Function Ansatz 
    '''
    def state(self,params):
        ''' Prepare State
        '''
        params0 = params[0:self._nparams_offset]
        params1 = params[self._nparams_offset:len(params)]
        v = self._ref.state(params0) 
        for i in range(0,len(params1)):
            generator = self._pool.ops_mat(self._ops_list[i]) 
            v = expm_multiply_parallel((params1[i]*generator), v)
        self._state = v
        return v

    def gradient(self,params):
        ''' Energy Gradient with respect to Variational Parameters
        '''
        ioff = self._nparams_offset
        params0 = params[0:ioff]
        params1 = params[ioff:len(params)]
        v0 = self.state(params) 
        Hv = self._ham.dot(v0)
        bra = cp.deepcopy(Hv)
        for i in reversed(range(0,len(params1))):
            generator = self._pool.ops_mat(self._ops_list[i]) 
            bra = expm_multiply_parallel((-params1[i]*generator), bra)
        bra = bra.conj().T
        grad = self._ref.gradient(params,bra)

        grad0 = []
        vH = Hv.conj().T
        grad0 = self.recurse(params1, grad0, vH, v0, len(params1))
        for i in range(len(params1)):
            grad.append(grad0[i])

        grad = np.asarray(grad)
        self._max_grad = np.max(np.abs(grad))

        return np.asarray(grad) 

    def recurse(self, params, grad, vH, v0, term):
        if term == len(params):
            vH = vH
            v0 = v0
        else:
            opA = self._pool.ops_mat(self._ops_list[term])
            vH = (expm_multiply_parallel(-opA*params[term], vH.conj().T)).conj().T
            v0 = expm_multiply_parallel(-opA*params[term], v0)
        opA = self._pool.ops_mat(self._ops_list[term-1])
        grad.insert(0,(2*vH.dot(opA.dot(v0)).toarray()[0][0].real))
        if term > 1:
            term -= 1
            self.recurse(params, grad, vH, v0, term)
        return np.asarray(grad)


    def update(self,params,nadd):
        '''
        '''
        grad = self.residual_gradient(params)

        list1 = self.update_operators(grad, nadd)
 
        self._niter = 0

        for i in range(len(list1)):
            self._ops_list.append(list1[i])
            params = np.append(params,0)

        return params


    def parse_parameter(self,parameters):
        paras = self.curr_params
        if len(self.curr_params)==len(parameters):
            paras = cp.deepcopy(parameters)
        else:
            m = 0
            for k in range(0, len(self.curr_params)):
                for i in range(0, len(self.curr_params[k])):
                    paras[k][i] = parameters[m]
                    m=m+1
        return paras
            
