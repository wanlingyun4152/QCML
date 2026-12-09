"""Draw individual sample-size figures for discussion; the SI combines them in S8."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from draw_S6_S8 import read, style, TITLES, COLORS, MARKERS, D, ROOT

def main():
    plt.rcParams.update({'font.family':'Liberation Serif','font.size':12,'axes.labelsize':12,
        'axes.linewidth':1.05,'xtick.major.size':4.6,'ytick.major.size':4.6,
        'xtick.minor.size':2.6,'ytick.minor.size':2.6,'legend.frameon':False,
        'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','mathtext.fontset':'stix'})
    dest=ROOT/'standalone';dest.mkdir(exist_ok=True)
    for tag,task,k in [('N2','n2',10),('LiH','lih_631gstar',5)]:
        fig,axs=plt.subplots(2,1,figsize=(5.4,6.0),sharex=True,layout='constrained')
        data=read(D/(tag+'_sample_size.csv'))
        series=([('nested','VQE','Farthest point'),('grid','VQE','Near-uniform')] if tag=='N2'
                else [('grid','VQE','Near-uniform')])
        for rule,ref,label in series:
            j=0 if rule=="nested" else 1
            selected=(tag=="LiH" or rule=="nested")
            rows=sorted((r for r in data if r['selection_rule']==rule and r['reference']==ref),
                        key=lambda r:int(r['n_train']))
            x=np.array([int(r['n_train']) for r in rows])
            def y(name):return np.array([float(r[name]) for r in rows])
            axs[0].fill_between(x,y('smallest_seed_RMSE_mHa'),y('largest_seed_RMSE_mHa'),color=COLORS[j],alpha=.1 if j==0 else .07,lw=0)
            for ax,key in zip(axs,['mean_RMSE_mHa','max_abs_test_error_mHa']):
                yy=y(key)
                ax.semilogy(x,yy,color=COLORS[j],marker=MARKERS[j],ms=4.1 if j==0 else 3.3,
                            mfc='none',mew=.9,lw=.95,ls='-' if j==0 else '--',label=label)
                if selected:ax.plot(k,yy[np.where(x==k)[0].item()],ls='none',marker='o',ms=8,mfc='none',mec=COLORS[j],mew=.85)
        for i,ax in enumerate(axs):
            ax.axhline(1,color='.45',lw=.85,ls=(0,(3,3)),zorder=0)
            ax.axvline(k,color='.6',lw=.8,ls=':',zorder=0)
            ax.set_title(('(a)  '+TITLES[task]) if i==0 else '(b)',loc='left',fontsize=12)
            ax.set_xlim((.9,36) if tag=='N2' else (.55,16.45))
            style(ax)
            ax.set_xticks([2,5,10,15,20,24,28,35] if tag=='N2' else [1,3,5,8,12,16])
            ax.xaxis.set_minor_locator(MultipleLocator(1))
        axs[0].set_ylabel('Mean test RMSE (mHa)')
        axs[1].set_ylabel(r'Max. $|\Delta E|$ (mHa)')
        axs[1].set_xlabel('Training geometries')
        axs[0].legend(loc='upper right',ncol=2,fontsize=9,handlelength=1.15,columnspacing=.7)
        axs[0].set_ylim((.048,85) if tag=='N2' else (.023,44))
        axs[1].set_ylim((.67,150) if tag=='N2' else (.18,79))
        filename='N2_sample_size' if tag=='N2' else 'LiH631_sample_size'
        for ext in ['pdf','svg','png']:
            fig.savefig(dest/(filename+'.'+ext),dpi=300,bbox_inches='tight',pad_inches=.06)
        plt.close(fig)
if __name__=='__main__':main()
