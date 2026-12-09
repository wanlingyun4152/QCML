import re
import numpy as np
import os 
#os.environ["OMP_NUM_THREADS"] = "6"
import sys 
#sys.path.append('/es01/home/shanghhui/mahuan/program/MBE-main/src')
from mbe import geometry_h_ring, MBE
from pyscf import gto, scf

def get_distance(coordinate_1,coordinate_2):
    assert(len(coordinate_1)==len(coordinate_2)==3)
    distance = 0
    for i in range(len(coordinate_1)):
        distance +=(coordinate_1[i]-coordinate_2[i])**2
    distance = np.sqrt(distance)
    return distance


def read_structure(file_name = 'structure.mol'):
    geometry = []
    mol_file = open(file_name,'r+')
    frags=[]
    line = mol_file.readline()
    while (line!=''):
        if (len(line)<4):
            pass
        elif (line[0]=='#'):
            pass
        else:
            atom = re.findall(r"[A-Z][a-z]*",line)
            coordinates = re.findall('-?\d+\.\d+',line)
            geometry.append([atom[0],[float(coordinates[0]),float(coordinates[1]),float(coordinates[2])]])
        line = mol_file.readline()
    return geometry


def print_structure_for_Gauss_View(geometry = None):
    if geometry == None:
        geometry = read_structure()
    GV_file = open('structure.com','w+')
    GV_file.write("# HF/3-21G** opt pop=full gfprint\n\nTitle: Created by Jmol version 14.31.60  2021-10-18 20:23\n\n0 1\n")
    for i in range(len(geometry)):
        GV_file.write(geometry[i][0]+'    '+str(geometry[i][1][0])+'   '+str(geometry[i][1][1])+'   '+str(geometry[i][1][2])+'   \n')
    GV_file.close()


class Fragment():
    ''' Define fragments (Maybe replaced with https://github.com/FragIt/fragit-main)
    '''  
    def __init__(self, geometry, mm_charges=None):
        ''' 
        '''       
        self._nfrag = 0
        self._qm_list = []
        self._geometry = geometry
        self._mm_list = []
        self._mm_charges = mm_charges
        
        self.get_qm_atom()
        self.get_mm_atom()

    def get_qm_atom(self):
        '''
        '''
        natom_per_fragment = 3
        self._nfrag = len(self._geometry)//natom_per_fragment
        for i in range(self._nfrag):
            frag = np.arange(natom_per_fragment*i,natom_per_fragment*i+3)
            #print(get_distance(geometry[frag[0]][1],geometry[frag[1]][1]))
            #print(get_distance(geometry[frag[0]][1],geometry[frag[2]][1]))
            #assert(get_distance(self._geometry[frag[0]][1],self._geometry[frag[1]][1])<1.0)
            #assert(get_distance(self._geometry[frag[0]][1],self._geometry[frag[2]][1])<1.0)
            self._qm_list.append(list(frag))

    def get_mm_atom(self):
        '''
        '''
        list_all = list(range(self._nfrag))
        for i in range(self._nfrag):
            self._mm_list.append([x for x in list_all if x not in self._qm_list[i]])
            

def get_():
    geometry = read_structure()
    print(geometry)
    fragment = []
    for i in range(len(geometry)):
        if (geometry[i][0]=='H'):
            pass
        elif (geometry[i][0]=='O'):
            frag = []
            frag.append(i)
            for j in range(len(geometry)):
                if (geometry[j][0]=='H'):
                    distance=get_distance(geometry[i][1],geometry[j][1])
                    print(distance)
            exit()
            ##to be finished


def get_qmmm_charges(geometry:list, basis:str='sto-3g'):
    ''' QMMM charges
    '''
    mol=gto.Mole()
    mol.atom = geometry
    #mol.atom=[]
    #for i in np.arange(len(geometry)):
    #    mol.atom.append(geometry[i])
    mol.basis = basis
    mol.build()
    hf = scf.HF(mol).run()
    (pop, chg), dip = hf.analyze(verbose=0,with_meta_lowdin=True)
    #print("Mulliken charges for QMMM\n")
    #print(chg)
    return chg


def get_total_energy(filename='structure.mol', basis='cc-pvdz',solver='ccsd'):
    ''' The total energy of the full system
    '''
    from pyscf import mp, cc
    mol = gto.Mole()
    mol.atom = read_structure(filename)
    mol.basis = basis
    mol.build()
    hf = scf.HF(mol).run()
    if solver=='HF':
        e_tot = hf.e_tot
    elif solver=='mp2':
        mp2 = mp.MP2(hf).run()
        e_tot = mp2.e_tot
    elif solver=='ccsd':
        cc = cc.CCSD(hf).run()
        e_tot = cc.e_tot
    else:
        e_tot = hf.e_tot

    return e_tot        


def get_mbe_energy(filename='structure.mol', basis='cc-pvdz',solver='ccsd',escorr=False,ccsd=True):
    ''' MBE driver
    '''
    from mbe_solver import pyscf_ccsd
    geometry = read_structure(filename)
    qmmm_charges = None
    if escorr:
        qmmm_charges = get_qmmm_charges(geometry,basis)
    fragment = Fragment(geometry,qmmm_charges)
    mbe = MBE(geometry,fragment,solver=solver,basis=basis,periodic=False,link_atom = False)
    #mbe = MBE(geometry,fragment,solver = 'ccsd', basis = 'cc-pvdz', periodic = False,link_atom = False)
    mbe_energy_1=(mbe.get_mbe_energy(1))
    mbe_energy_2=(mbe.get_mbe_energy(2))
    #mbe_energy_3=(mbe.get_mbe_energy(3))
    scf_energy=(mbe.mf.e_tot)
    print('many body expansion calculation finished scf energy = ',scf_energy)
    #print(scf_energy)
    print('mbe energy 1 :', mbe_energy_1)
    #print(mbe_energy_1)
    print('mbe energy 2 :', mbe_energy_2)
    print(mbe.mbe_1)
    print(mbe.mbe_2)

    if ccsd:
        eccsd = pyscf_ccsd(geometry,basis=basis)
        print('CCSD energy', eccsd)
    #print(mbe_energy_2)
    #print('mbe_energy_3:')
    #print(mbe_energy_3)
    return mbe

def test():
    geometry = read_structure()
    atom_list = range(6)
    energy = run_vqechem_water_hexamer(geometry = geometry , atom_list = atom_list , basis ='sto-3g' , link_atom = False)
'''
    mol = gto.Mole()
    mol.atom = geometry[0:6]
    mol.basis = 'sto-3g'
    mol.spin = 0
    mf = scf.RHF(mol)
    mf.vervose = 3
    mf.max_cycle = 1000
    return mol,mf
'''

if __name__=="__main__":
    mbe = get_mbe_energy()
