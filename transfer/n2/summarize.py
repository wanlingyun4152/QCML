"""Collect every seed and geometry; plot the learning curve. Requires numpy and matplotlib."""
import argparse,csv,hashlib,json,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from run_size import ROOT,pick
read=lambda p:json.loads(Path(p).read_text())
def savecsv(p,rows):
    with Path(p).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def readcsv(p,delim='\t'):
    with Path(p).open() as f:return list(csv.DictReader(f,delimiter=delim))
def collect(runs,out):
    out.mkdir(exist_ok=True,parents=True)
    m=read(ROOT/'inputs/n2/manifest.json');index=m['split_indices']['train'];val=m['split_indices']['val'];test=m['split_indices']['test']
    config=read(ROOT/'protocol.json'); criterion=config['descriptive_criterion_mHa']
    sizes=sorted(set(config['nested_sizes'])|set(read(ROOT/'refinement.json')['additional_sizes'])|set(read(ROOT/'threshold_gap.json')['sizes']))
    assert sizes==list(range(2,21))+[24,28,32,35]
    long=[];points=[];summ=[];subsets=[];control=[];alph={}
    for k in sizes:
        orders={sam:pick(index,k,sam) for sam in ('nested','grid')}
        for sch in ['nested','grid']:
            other=(sch=='grid' and orders['nested']==orders['grid'])
            folder=runs/('nested' if other else sch)/f'n{k:02d}'
            record_ids=[index[j] for j in orders[sch]]
            assert len(record_ids)==k and set(record_ids).isdisjoint(val+test)
            subsets.append(dict(n_train=k,layout=sch,geometry_indices=';'.join(map(str,record_ids)),R_angstrom=';'.join('%.2f'%(0.9+.05*i) for i in record_ids),identical_across_layouts=orders['nested']==orders['grid']))
            seed_results=[];geos=[]
            for s in range(3):
                d=folder/f'seed{s}'
                done=read(d/'done.json'); tr=read(d/'training_result.json'); met=read(d/'test_metrics.json'); ids=read(d/'subset.json')
                assert ids['train_indices']==record_ids and ids['validation_indices']==val and ids['test_indices']==test
                assert done['config']['source_sha256']==config['source_sha256'][str(s)] and tr['test_labels_opened'] is False
                r=readcsv(d/'test_results.tsv')
                assert len(r)==9 and [int(j['index']) for j in r]==test
                a=np.array([float(j['energy_error_mHa']) for j in r]);F=np.array([float(j['fidelity_to_VQE']) for j in r])
                assert all(int(j['prediction_VQE_steps'])==0 for j in r) and all((0<=F)&(F<=1+1e-11))
                er=np.sqrt(np.mean(a*a)); assert abs(er-met['energy_RMSE_mHa'])<1e-9
                assert abs(max(abs(a))-met['energy_max_abs_mHa'])<1e-8
                predfile=d/'test_predictions.npz'
                with np.load(predfile,allow_pickle=False) as z:
                    yhat=z['theta_pred'].copy();yr=z['theta_VQE'].copy()
                    alphaerr=np.sqrt(np.mean((yhat.astype(float)-yr)**2))
                    assert yhat.shape==(9,135) and abs(alphaerr-met['parameter_RMSE'])<1e-10
                if k==35 and sch=='nested':
                    with np.load(ROOT/'published35'/f'seed{s}'/'test_predictions.npz') as orig: 
                        diff=np.max(abs(orig['theta_pred']-yhat))
                    origmet=read(ROOT/'published35'/f'seed{s}'/'test_metrics.json')
                    ori=read(ROOT/'published35'/f'seed{s}'/'best_meta.json')
                    control.append(dict(seed=s,max_abs_difference_all_1215_amplitudes=float(diff),published_energy_RMSE_mHa=origmet['energy_RMSE_mHa'],replicate_energy_RMSE_mHa=er,published_best_epoch=ori['epoch'],replicate_best_epoch=tr['best_epoch']))
                arrkey=f'{sch}_n{k:02d}_seed{s}'
                if not other:alph[arrkey]=yhat
                seedrec=dict(layout=sch,n_train=k,seed=s,energy_RMSE_mHa=float(er),max_abs_energy_error_mHa=max(abs(a)),max_error_R_A=float(r[np.argmax(abs(a))]['R_angstrom']),min_fidelity=float(np.min(F)),test_amp_RMSE=alphaerr,val_amp_RMSE=tr['validation']['parameter_RMSE'],best_epoch=tr['best_epoch'],epochs_run=tr['epochs_completed'],training_seconds=tr['training_seconds_including_validation'],pass_RMSE_1mHa=int(er<=criterion),identical_layout_reused=other)
                seed_results.append(seedrec);long.append(seedrec)
                for j in r:
                    rec=dict(layout=sch,n_train=k,seed=s,grid_index=int(j['index']),R_angstrom=float(j['R_angstrom']),E_VQE_Ha=float(j['E_VQE_Eh']),E_QCML_Ha=float(j['E_QCML_Eh']),signed_error_mHa=float(j['energy_error_mHa']),abs_error_mHa=float(j['absolute_energy_error_mHa']),fidelity_to_VQE=float(j['fidelity_to_VQE']),amplitude_RMSE=float(j['parameter_RMSE']))
                    geos.append(rec);points.append(rec)
            errs=[j['energy_RMSE_mHa'] for j in seed_results];worst=max(geos,key=lambda j:j['abs_error_mHa'])
            summ.append(dict(n_train=k,n_val=9,n_held_out_test_geometries=9,n_target_VQE_labels_for_fit_and_selection=k+9,layout=sch,mean_per_seed_energy_RMSE_mHa=float(np.mean(errs)),sample_SD_mHa=float(np.std(errs,ddof=1)),min_seed_RMSE_mHa=min(errs),max_seed_RMSE_mHa=max(errs),seeds_RMSE_le_1mHa=sum(e<=criterion for e in errs),points_abs_err_le_1mHa_of_27=sum(j['abs_error_mHa']<=criterion for j in geos),worst_point_abs_error_mHa=worst['abs_error_mHa'],worst_point_R_A=worst['R_angstrom'],worst_point_seed=worst['seed'],min_fidelity=min(j['fidelity_to_VQE'] for j in geos),identical_layouts=orders['nested']==orders['grid']))
    assert len(control)==3
    savecsv(out/'N2_sample_size.csv',summ);savecsv(out/'by_seed.csv',long);savecsv(out/'by_geometry.csv',points);savecsv(out/'training_geometries.csv',subsets);savecsv(out/'published35_reproduction.csv',control)
    alph.update(test_R_angstrom=np.array([0.9+.05*i for i in test]),test_theta_VQE=yr);np.savez_compressed(out/'all_test_amplitudes.npz',**alph)
    return summ,points
def figs(summ,pts,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator,FuncFormatter,LogLocator
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],'mathtext.fontset':'stix','font.size':10,'axes.linewidth':.85,'xtick.direction':'in','ytick.direction':'in','xtick.top':True,'ytick.right':True,'legend.frameon':False,'pdf.fonttype':42,'ps.fonttype':42})
    colors={'grid':'#1F69A5','nested':'#B54C21'}; labels={'grid':'Near-uniform grid','nested':'Nested farthest-point'}
    fig,axes=plt.subplots(1,2,figsize=(9,3.65))
    for ax,field,ylab,tag in zip(axes,['mean_per_seed_energy_RMSE_mHa','max_seed_RMSE_mHa'],['Mean test energy RMSE (mHa)','Largest seed RMSE (mHa)'],['(a)','(b)']):
        ax.set_yscale('log');ax.axhline(1,color='#48545b',ls=(0,(4,3)),lw=.85,zorder=0)
        for s,marker,ls in [('nested','s','--'),('grid','o','-')]:
            rr=[i for i in summ if i['layout']==s]
            ax.plot([j['n_train'] for j in rr],[j[field] for j in rr],linestyle=ls,color=colors[s],marker=marker,mec=colors[s],mfc='white',ms=3.9,lw=1.2,label=labels[s],zorder=2)
        ax.set(xlim=(1,36),ylim=(.24,55),xticks=[2,4,8,12,16,20,24,28,32,35],xlabel='Number of N$_2$ training geometries',ylabel=ylab)
        ax.text(.965,.96,tag,va='top',ha='right',transform=ax.transAxes,fontweight='bold',fontsize=12)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v,pos:'%g'%v));ax.tick_params(which='major',length=4.1);ax.tick_params(which='minor',length=2.2)
    legend_handles=[Line2D([],[],color=colors['grid'],lw=1.3,marker='o',mfc='white',ms=4,label=labels['grid']),Line2D([],[],color=colors['nested'],lw=1.3,ls='--',marker='s',mfc='white',ms=4,label=labels['nested']),Line2D([],[],color='#48545b',ls='--',lw=.85,label='1 mHa criterion')]
    fig.legend(handles=legend_handles,loc='upper center',bbox_to_anchor=(.515,1.006),ncol=3,handlelength=2)
    fig.subplots_adjust(left=.078,bottom=.17,right=.985,top=.89,wspace=.24)
    for ext in ['pdf','png']:fig.savefig(out/('N2_training_size.'+ext),dpi=260,bbox_inches='tight',pad_inches=.06)
    plt.close(fig)
    # State the average explicitly; it is over seeds at each of the nine held-out geometries.
    fig,ax=plt.subplots(figsize=(6.3,3.55))
    for k,scheme,c,m,title in [(10,'nested','#AC5228','v','10, farthest-point'),(11,'grid','#357C51','s','11, near-uniform'),(16,'grid','#2367A2','o','16, near-uniform'),(35,'grid','#393C44','D','35, full pool')]:
        data=[p for p in pts if p['n_train']==k and p['layout']==scheme];rs=sorted(set(p['R_angstrom'] for p in data));ys=[np.mean([p['abs_error_mHa'] for p in data if abs(p['R_angstrom']-r)<1e-8]) for r in rs]
        ax.plot(rs,ys,marker=m,color=c,mfc='white',lw=1.15,ms=4.1,label=title)
    ax.set(yscale='log',xlabel=r'N–N bond length ($\mathregular{\AA}$)',ylabel='Mean absolute energy error (mHa)',xlim=(.96,3.54),xticks=[1.05,1.35,1.65,1.95,2.25,2.55,2.85,3.15,3.45]);ax.yaxis.set_major_formatter(FuncFormatter(lambda v,pos:'%g'%v));ax.axhline(1,color='#48545b',ls=(0,(4,3)),lw=.8,zorder=0);ax.legend(loc='lower center',bbox_to_anchor=(.5,1.018),ncol=2,fontsize=8.7,handlelength=2,borderaxespad=0)
    fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(out/('N2_errors_by_bond_length.'+ext),dpi=240,bbox_inches='tight',pad_inches=.06)
    plt.close(fig)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--runs',type=Path,default=ROOT/'runs');a.add_argument('--out',type=Path,default=ROOT/'results');args=a.parse_args()
    s,p=collect(args.runs,args.out);figs(s,p,args.out)
