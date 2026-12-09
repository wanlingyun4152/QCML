#!/usr/bin/env python3
"""Draw SI figures from the supplied measured tables; no training or VQE."""
import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator,ScalarFormatter

ROOT=Path(__file__).resolve().parents[1]
FIG=ROOT/'figure/SI_figure'
COLORS=['#347fba','#cb3c33','#258b62'];MARKERS=['o','s','^']
TASKS=['n2','lih_631gstar']
TITLES={'lih_631gstar':'LiH/UCCSD, 6-31G*','n2':r'N$_2$/UCCSD'}


def read(path,delimiter=','):
    with path.open() as f:return list(csv.DictReader(f,delimiter=delimiter))


def write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def style(ax):
    ax.tick_params(direction='in',which='both',top=True,right=True)
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    if ax.get_yscale()=='linear':
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))


def save(fig,name):
    for ext in ['pdf','png','svg']:
        fig.savefig(FIG/(name+'.'+ext),dpi=350,bbox_inches='tight',pad_inches=.06)
    plt.close(fig)



def main():
    import argparse
    global FIG
    parser=argparse.ArgumentParser(description='Plot only final SI Figure S9 from the unsmoothed LiH trajectory.')
    parser.add_argument('--trajectory',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args(); FIG=args.out; FIG.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'Liberation Serif','font.size':12,'axes.labelsize':12,
        'axes.linewidth':1.05,'xtick.major.size':4.6,'ytick.major.size':4.6,
        'xtick.minor.size':2.6,'ytick.minor.size':2.6,'legend.frameon':False,
        'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','mathtext.fontset':'stix'})
    trajectory=np.genfromtxt(args.trajectory,delimiter='\t',names=True)
    t=trajectory['time_fs']
    assert len(t)==3201
    gradient_H=trajectory['gH_z']
    assert np.max(abs(gradient_H+trajectory['gLi_z']))<1e-12
    dr=np.diff(trajectory['R_angstrom'])/0.529177210903
    work=np.r_[0.,np.cumsum(-0.5*(gradient_H[1:]+gradient_H[:-1])*dr)]
    dK=trajectory['Ekin_Eh']-trajectory['Ekin_Eh'][0]
    dV=trajectory['E_pred_Eh']-trajectory['E_pred_Eh'][0]
    dE=trajectory['delta_Etot_Eh']
    residual=dK-work
    assert np.isclose(np.max(abs(residual))*1e6,0.050023835290594676,rtol=1e-7)
    assert np.isclose(np.max(abs(dE))*1000,0.03838357857155472,rtol=1e-9)
    diagnostic=[dict(time_fs=float(a),R_angstrom=float(b),delta_Etot_mHa=float(c),delta_Epot_mHa=float(d),delta_Ekin_mHa=float(e),work_mHa=float(f),force_work_residual_microHa=float(g))
        for a,b,c,d,e,f,g in zip(t,trajectory['R_angstrom'],1000*dE,1000*dV,1000*dK,1000*work,1e6*residual)]
    write(FIG/'LiH_NVE_diagnostics.csv',diagnostic)
    fig,axes=plt.subplots(2,2,figsize=(10.6,6.8),layout='constrained',sharex=True)
    axes[0,0].plot(t,trajectory['R_angstrom'],color='#347fba',lw=1.0,label='NEV-LiH')
    axes[0,0].set_ylabel('Bond length (Å)')
    axes[0,1].plot(t,1000*dE,color='#347fba',lw=1.0,label='NEV-LiH')
    axes[0,1].set_ylabel(r'$\Delta E_{\rm tot}$ (mHa)')
    for v,c,label in [(1000*dV,'#cb3c33',r'$\Delta E_{\rm pot}$'),(1000*dK,'#258b62',r'$\Delta K$'),(1000*dE,'#347fba',r'$\Delta E_{\rm tot}$')]:
        axes[1,0].plot(t,v,color=c,lw=.9,label=label)
    axes[1,0].set_ylabel('Energy change (mHa)')
    axes[1,1].plot(t,1e6*residual,color='#347fba',lw=1.0)
    axes[1,1].set_ylabel(r'$\Delta K-W_{\rm trap}$ ($\mu$Ha)')
    for i,ax in enumerate(axes.flat):
        ax.set_title('('+chr(97+i)+')',loc='left',fontsize=12)
        ax.set_xlim(0,float(t[-1]));ax.set_xticks([0,40,80,120,160,190]);style(ax)
        if i<3:ax.legend(loc='upper right',fontsize=10,ncol=3 if i==2 else 1)
        if i>=2:ax.set_xlabel('Time (fs)')
    save(fig,'LiH_NVE_Trajectory_and_Energy')
    print('SI_FIGURES_GENERATED',FIG,flush=True)


if __name__=='__main__':main()
