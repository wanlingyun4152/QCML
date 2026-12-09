#!/usr/bin/env python3
"""Draw S6--S8 in the manuscript's original SI style using the supplied few-point tables."""
import argparse,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator,ScalarFormatter

ROOT=Path(__file__).resolve().parents[1]
FIG=ROOT/'figure/SI_figure'
D=ROOT/'SI_data'
from matplotlib.ticker import MultipleLocator
COLORS=['#347fba','#cb3c33','#258b62'];MARKERS=['o','s','^']
TASKS=['n2','lih_631gstar']
TITLES={'lih_631gstar':'LiH/UCCSD, 6-31G*','n2':r'N$_2$/UCCSD'}


def read(path,delimiter=','):
    with path.open() as f:return list(csv.DictReader(f,delimiter=delimiter))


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



def configure():
    plt.rcParams.update({'font.family':'Liberation Serif','font.size':12,'axes.labelsize':12,
        'axes.linewidth':1.05,'xtick.major.size':4.6,'ytick.major.size':4.6,
        'xtick.minor.size':2.6,'ytick.minor.size':2.6,'legend.frameon':False,
        'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','mathtext.fontset':'stix'})

def plot_n2():
    points=read(D/"N2_held_out.csv")
    dense=read(D/"N2_reference_curve.csv")
    # N2: one VQE reference throughout the PES, error and state-overlap panels.
    RD=np.array([float(r['R_A']) for r in dense])
    VD=np.array([float(r['E_VQE_Ha']) for r in dense])
    assert len(RD)==53
    assert np.isclose(RD[np.argmin(VD)],1.20)
    fig=plt.figure(figsize=(8.4,6.2),layout='constrained')
    gs=fig.add_gridspec(2,2,height_ratios=[1.3,1])
    energy=fig.add_subplot(gs[0,:]);error=fig.add_subplot(gs[1,0]);infidelity=fig.add_subplot(gs[1,1])
    energy.plot(RD,VD,'k-',lw=1.5,label='VQE (53 geometries)')
    for seed,color,marker in zip(range(3),COLORS,MARKERS):
        rows=sorted([r for r in points if int(r['seed'])==seed],key=lambda r:float(r['R_A']))
        R=np.array([float(r['R_A']) for r in rows]);assert len(R)==9
        for r in rows:
            v=next(a for a in dense if np.isclose(float(a['R_A']),float(r['R_A'])))
            assert abs(float(r['E_VQE_Eh'])-float(v['E_VQE_Ha']))<1e-12
        energy.plot(R,[float(r['E_QCML_Eh']) for r in rows],ls='none',color=color,marker=marker,ms=5,mfc='none',mew=1,label='QCML, seed %d'%seed)
        error.semilogy(R,[abs(float(r['QCML_minus_VQE_mHa'])) for r in rows],color=color,marker=marker,ms=4.7,mfc='none',mew=1,lw=.9,label='Seed %d'%seed)
        f=1-np.array([float(r['fidelity_QCML_to_VQE']) for r in rows]);assert (f>0).all()
        infidelity.semilogy(R,f,color=color,marker=marker,ms=4.7,mfc='none',mew=1,lw=.9,label='Seed %d'%seed)
    energy.set_ylabel('Total energy (Ha)')
    error.set_ylabel(r'$|E_{\rm QCML}-E_{\rm VQE}|$ (mHa)')
    infidelity.set_ylabel(r'$1-F_{\rm QCML,VQE}$')
    for i,ax in enumerate([energy,error,infidelity]):
        ax.set_title('('+chr(97+i)+')'+('  '+TITLES['n2'] if i==0 else ''),loc='left',fontsize=12)
        ax.set_xlim(.85,3.55);ax.set_xlabel('Bond length (Å)');style(ax)
    energy.legend(loc='upper right',fontsize=10,ncol=2)
    error.legend(loc='upper right',fontsize=9,ncol=3,handlelength=1.1,columnspacing=.7)
    infidelity.legend(loc='upper right',fontsize=9,ncol=3,handlelength=1.1,columnspacing=.7)
    span=float(np.ptp(VD));energy.set_ylim(VD.min()-.07*span,VD.max()+.14*span)
    save(fig,'N2_Finetuning_VQE')


def lih_surface(points, dense):
    """Plot one set of three LiH fits evaluated against the same VQE reference."""
    rd=np.array([float(r['R_A']) for r in dense])
    vd=np.array([float(r['E_VQE_Ha']) for r in dense])
    if len(rd)!=202 or not np.all(np.diff(rd)>0):raise ValueError("Expected the 202 distinct ordered LiH geometries")
    grid={round(r,7):v for r,v in zip(rd,vd)}
    fig=plt.figure(figsize=(8.4,6.2),layout='constrained')
    gs=fig.add_gridspec(2,2,height_ratios=[1.3,1])
    energy=fig.add_subplot(gs[0,:]);error=fig.add_subplot(gs[1,0]);infidelity=fig.add_subplot(gs[1,1])
    energy.plot(rd,vd,'k-',lw=1.5,label='VQE (202 geometries)')
    expected=None
    for seed,color,marker in zip(range(3),COLORS,MARKERS):
        rows=sorted((r for r in points if int(r['seed'])==seed),key=lambda r:float(r['R_A']))
        x=np.array([float(r['R_A']) for r in rows])
        if len(x)!=30 or len(np.unique(x))!=30:raise ValueError("Expected 30 held-out geometries per seed")
        if expected is not None and not np.array_equal(expected,x):raise ValueError("Different test sets by seed")
        expected=x
        ref=np.array([float(r['E_VQE_Eh']) for r in rows])
        pred=np.array([float(r['E_QCML_Eh']) for r in rows])
        f=np.array([float(r['fidelity_QCML_to_VQE']) for r in rows])
        if not np.allclose(ref,[grid[round(xx,7)] for xx in x],atol=1e-9,rtol=0):
            raise ValueError("Mismatch between scan and test reference")
        err=1000*np.abs(pred-ref)
        if not np.allclose(err,[abs(float(r['QCML_minus_VQE_mHa'])) for r in rows],atol=1e-8,rtol=0):
            raise ValueError("Mismatch in reported energy difference")
        if np.any(err<=0) or np.any(f>=1) or np.any(f<0):raise ValueError("Invalid logarithmic axis values")
        energy.plot(x,pred,ls='none',color=color,marker=marker,ms=5,mfc='none',mew=1,label='QCML, seed %d'%seed)
        for ax,yy in [(error,err),(infidelity,1-f)]:
            ax.semilogy(x,yy,color=color,marker=marker,ms=4.7,mfc='none',mew=1,lw=.9,label='Seed %d'%seed)
    energy.set_ylabel('Total energy (Ha)')
    error.set_ylabel(r'$|E_{\rm QCML}-E_{\rm VQE}|$ (mHa)')
    infidelity.set_ylabel(r'$1-F_{\rm QCML,VQE}$')
    for i,ax in enumerate((energy,error,infidelity)):
        ax.set_title('('+chr(97+i)+')'+('  '+TITLES['lih_631gstar'] if i==0 else ''),loc='left',fontsize=12)
        ax.set_xlim(.8,2.8);ax.set_xlabel('Bond length (Å)');style(ax)
    energy.legend(loc='upper right',fontsize=10,ncol=2)
    for ax in (error,infidelity):
        lo,hi=ax.get_ylim()
        ax.set_ylim(lo,hi*(hi/lo)**.14)
        ax.legend(loc='upper right',fontsize=9,ncol=3,handlelength=1.1,columnspacing=.7)
    span=float(np.ptp(vd));energy.set_ylim(vd.min()-.07*span,vd.max()+.14*span)
    return fig

def plot_lih():
    save(lih_surface(read(D/'LiH_held_out.csv'),read(D/'LiH_reference_curve.csv')),'LiH631_Finetuning_Accuracy')

def plot_convergence():
    # The upper two rows use the sample count. Only the bottom row uses epochs.
    fig,axes=plt.subplots(3,2,figsize=(8.4,8.25),layout='constrained',
                         gridspec_kw={'height_ratios':[1,1,1.12]})
    for c,(short,task,k) in enumerate([('N2','n2',10),('LiH','lih_631gstar',5)]):
        rows=read(D/(short+'_sample_size.csv'))
        upper,mid,epochs=axes[:,c]
        specs=[('nested','VQE','Farthest point'),('grid','VQE','Near-uniform')] if short=='N2' else [('grid','VQE','Near-uniform')]
        for rule,ref,name in specs:
            j=0 if rule=="nested" else 1
            selected=(short=="LiH" or rule=="nested")
            tt=sorted((r for r in rows if r['selection_rule']==rule and r['reference']==ref),key=lambda a:int(a['n_train']))
            X=np.array([int(r['n_train']) for r in tt])
            m=np.array([float(r['mean_RMSE_mHa']) for r in tt]);mx=np.array([float(r['max_abs_test_error_mHa']) for r in tt])
            lo=np.array([float(r['smallest_seed_RMSE_mHa']) for r in tt]);hi=np.array([float(r['largest_seed_RMSE_mHa']) for r in tt])
            color=COLORS[j]; marker=MARKERS[j]
            upper.fill_between(X,lo,hi,color=color,alpha=.10 if not j else .07,lw=0)
            for ax,y in [(upper,m),(mid,mx)]:
                ax.semilogy(X,y,color=color,marker=marker,ms=4.1 if not j else 3.3,mfc='none',mew=.9,lw=.95,ls='-' if not j else '--',label=name)
                if selected:
                    pos=np.where(X==k)[0].item();ax.plot(k,y[pos],mfc='none',mec=color,mew=.85,ms=7.4,marker='o',ls='none')
        for a in [upper,mid]:
            a.axhline(1,color='.45',lw=.85,ls=(0,(3,3)),zorder=0)
            a.axvline(k,color='.6',lw=.8,ls=':',zorder=0);a.set_xlabel('Training geometries')
            a.set_xlim((.9,36) if short=='N2' else (.55,16.45))
            style(a);a.set_xticks([2,5,10,15,20,24,28,35] if short=='N2' else [1,3,5,8,12,16])
            a.xaxis.set_minor_locator(MultipleLocator(1))
        upper.set_ylim((.048,85) if c==0 else (.023,44));mid.set_ylim((.67,150) if c==0 else (.18,79))
        upper.set_ylabel('Mean test RMSE (mHa)');mid.set_ylabel(r'Max. $|\Delta E|$ (mHa)')
        upper.legend(loc='upper right',fontsize=9,ncol=2,handlelength=1.15,columnspacing=.65)
        selecteds=read(D/(short+'_per_seed.csv'))
        for seed,color in enumerate(COLORS):
            h=read(D/'histories'/short/('seed%d'%seed)/'history.tsv','\t')
            x=[int(r['epoch']) for r in h]
            epochs.semilogy(x,[float(r['train_eval_MSE']) for r in h],color=color,ls='--',lw=.8,alpha=.65)
            epochs.semilogy(x,[float(r['validation_MSE']) for r in h],color=color,lw=1.05,label='Seed %d'%seed)
            sel=next(r for r in selecteds if int(r['seed'])==seed)
            epochs.plot(int(sel['best_epoch']),float(sel['val_MSE']),marker='*',color=color,ms=7.5)
        epochs.axvspan(0,50,color='.88',alpha=.6,zorder=-1);epochs.set_xlabel('Epoch');epochs.set_ylabel('Parameter MSE')
        epochs.legend(loc='upper right',fontsize=8.5,ncol=3,handlelength=1.0,columnspacing=.65);style(epochs)
        for q,(ax,ch) in enumerate(zip((upper,mid,epochs),'ace' if c==0 else 'bdf')):
            ax.set_title('('+ch+')'+('  '+TITLES[task] if not q else ''),loc='left',fontsize=12)
    save(fig,'Finetuning_Learning_Curves')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--figures',nargs='+',choices=['S6','S7','S8'],default=['S6','S7','S8'])
    args=parser.parse_args()
    configure();FIG.mkdir(exist_ok=True,parents=True)
    for name in args.figures:
        {'S6':plot_n2,'S7':plot_lih,'S8':plot_convergence}[name]()
if __name__=='__main__':main()
