#!/usr/bin/python
#

from scipy.fftpack import fft,fftfreq
import numpy as np

def spec(filename,nstep):
    x0 = np.loadtxt(filename)
    xx = x0[:,3]
    fx = fft(xx-np.average(xx))
    fx_max = np.max(np.abs(fx))
    for i in range(xx.shape[0]):
        print(x0[i,0],np.abs(fx[i]))
    kk = np.nonzero(np.abs(fx)>(fx_max-0.001))
    omega=33.35640951981521 * 1E3 * fftfreq(nstep, 0.002418)*4.5563*1e-6
    print("excitation energy = %f" %(kk[0][0]*omega[1]))

if __name__== "__main__":
    spec()

