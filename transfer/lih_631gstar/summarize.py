"""Compile the fixed-VQE and same-basis FCI comparisons from all completed runs."""
from pathlib import Path
import argparse,csv,json
from collections import defaultdict
import numpy as np
from run_study import ROOT,setup,read,save,csvwrite,sha
from geometry_checks import extra_designs
from interior_checks import interior
REFS=('VQE','FCI')
def load_csv(p):
    with Path(p).open() as f:return list(csv.DictReader(f))
def collect(root,out):
    primary,_=setup();additional=extra_designs()
    designs=[dict(d,analysis='primary') for d in primary]+[dict(d,analysis='third_point_or_interior_pair') for d in additional]+[dict(d,analysis='interior_nodes') for d in interior()]
    bykey=defaultdict(list)
    for d in designs:bykey[d['fit_key']].append(d)
    out.mkdir(parents=True,exist_ok=True);summary=[];seed_rows=[];point_rows=[];sets=[];baseline=[];thetas={}
    task=read(ROOT/'protocol.json');base=ROOT/'inputs/lih_631gstar';m=read(base/'manifest.json');rlock=load_csv(out/'matched_references.csv')
    with np.load(base/'test.npz',allow_pickle=False) as z: y=z['theta'].copy();te=z['index'].copy();R=z['R_angstrom'].copy()
    for q,idx,rr in zip(rlock,te,R):assert int(q['index'])==idx and float(q['R_A'])==rr
    for key in sorted(bykey):
        ds=bykey[key];d=ds[0];folder=root/key;seeds=[];geos=[]
        for s in range(3):
            f=folder/f'seed{s}';fit=read(f/'done.json');score=read(f/'scored.json');tr=read(f/'training_result.json');pred=f/'test_predictions.npz';af=f/'physics.csv'
            assert fit['guard']['train_indices']==d['train_indices'] and fit['guard']['val_indices']==d['val_indices'] and fit['guard']['sha_source']==task['source_sha256'][str(s)]
            assert tr['test_labels_opened'] is False and score['guard']['fit_run']==fit['guard'] and sha(af)==score['physics_sha'] and sha(pred)==score['guard']['theta_hash']
            assert set(d['train_indices']).isdisjoint(te) and set(d['val_indices']).isdisjoint(te)
            ar=load_csv(af); assert len(ar)==len(te)==30
            with np.load(pred,allow_pickle=False) as z:
                assert np.array_equal(z['index'],te) and np.array_equal(z['R_angstrom'],R);yh=z['theta_pred'].copy()
            assert yh.shape==(30,434);thetas[key+'_seed'+str(s)]=yh
            par=np.sqrt(np.mean((yh.astype(float)-y)**2));rr=dict(fit_key=key,n_val=d['n_val'],n_train=d['n_train'],seed=s,selected_epoch=fit['best_epoch'],epochs_run=fit['epochs_run'],validation_amplitude_MSE=fit['selected_val_MSE'],test_amplitude_RMSE=par)
            for j,a in enumerate(ar):
                a={k:(int(v) if k=='index' else float(v)) for k,v in a.items()};assert a['index']==te[j] and a['R_A']==R[j] and max(abs(a['E_'+ref+'_Ha']-float(rlock[j]['E_'+ref+'_Ha'])) for ref in REFS)<1e-10
                ge=dict(fit_key=key,n_val=d['n_val'],n_train=d['n_train'],seed=s,**a);geos.append(ge);point_rows.append(ge)
            for ref in REFS:
                raw=np.array([float(a['QCML_minus_'+ref+'_mHa']) for a in ar]);ab=np.abs(raw)
                rmse=np.mean(raw**2)**.5;j=int(np.argmax(ab));rr.update({ref+'_RMSE_mHa':rmse,ref+'_max_abs_mHa':ab[j],ref+'_worst_R_A':R[j],ref+'_Fmin':min(float(a['fidelity_to_'+ref]) for a in ar),ref+'_abs_short_mHa':ab[0],ref+'_abs_long_mHa':ab[-1],ref+'_points_le_1mHa':int(np.sum(ab<=1))})
            seeds.append(rr);seed_rows.append(rr)
            if d['n_val']==30 and d['n_train']==16:
                path=ROOT/'published16'/f'seed{s}'
                with np.load(path/'test_predictions.npz',allow_pickle=False) as z:diff=float(np.max(abs(yh-z['theta_pred'])))
                meta=read(path/'best_meta.json');met=read(path/'test_metrics.json')
                baseline.append(dict(seed=s,max_abs_amplitude_difference=diff,original_selected_epoch=meta['epoch'],new_selected_epoch=rr['selected_epoch'],original_VQE_RMSE_mHa=met['energy_RMSE_mHa'],new_VQE_RMSE_mHa=rr['VQE_RMSE_mHa'],new_FCI_RMSE_mHa=rr['FCI_RMSE_mHa']))
        for a in ds:
            row=dict(analysis=a['analysis'],n_val=a['n_val'],n_train=a['n_train'],target_VQE_labels_train_plus_val=a['n_train']+a['n_val'],n_test=30,layout=a['layout'],fit_key=key,train_R_A=';'.join(format(i,'.4f').rstrip('0').rstrip('.') for i in a['train_R_A']))
            for ref in REFS:
                terms=np.array([x[ref+'_RMSE_mHa'] for x in seeds]);abskey='QCML_minus_'+ref+'_mHa';worst=max(geos,key=lambda v:abs(v[abskey]))
                row.update({ref+'_mean_RMSE_mHa':float(terms.mean()),ref+'_sd_over_seeds_mHa':float(terms.std(ddof=1)),ref+'_worst_seed_RMSE_mHa':float(terms.max()),ref+'_worst_point_mHa':abs(worst[abskey]),ref+'_worst_point_R_A':worst['R_A'],ref+'_worst_point_seed':worst['seed'],ref+'_lowest_fidelity':min(v['fidelity_to_'+ref] for v in geos),ref+'_short_end_max_abs_mHa':max(x[ref+'_abs_short_mHa'] for x in seeds),ref+'_long_end_max_abs_mHa':max(x[ref+'_abs_long_mHa'] for x in seeds),ref+'_seeds_RMSE_le_1mHa':int((terms<=1).sum()),ref+'_points_abs_le_1mHa_outof90':sum(x[ref+'_points_le_1mHa'] for x in seeds)})
            summary.append(row)
            sets.append(dict(analysis=a['analysis'],layout=a['layout'],n_val=a['n_val'],n_train=a['n_train'],fit_key=key,train_indices=';'.join(map(str,a['train_indices'])),train_R_A=row['train_R_A'],validation_R_A=';'.join(map(str,a['val_R_A']))))
    assert len(baseline)==3 and all(v['max_abs_amplitude_difference']==0 and v['original_selected_epoch']==v['new_selected_epoch'] and abs(v['original_VQE_RMSE_mHa']-v['new_VQE_RMSE_mHa'])<1e-9 for v in baseline)
    order=lambda a:(a['analysis']!='primary',-a['n_val'],a['n_train'],a['layout'])
    summary.sort(key=order);sets.sort(key=order)
    csvwrite(out/'LiH_631Gstar_sample_size.csv',summary);csvwrite(out/'geometries.csv',sets);csvwrite(out/'by_seed.csv',seed_rows);csvwrite(out/'by_geometry.csv',point_rows);csvwrite(out/'reproduce_published16.csv',baseline)
    np.savez_compressed(out/'test_amplitudes.npz',**thetas,test_theta_VQE=y,test_R_A=R,test_index=te)
    info=dict(n_layout_descriptions=len(summary),distinct_designs=len(bykey),distinct_models=len(seed_rows),unique_scored_predictions=len(point_rows),n_test=30,n_valid_amplitudes_per_geometry=434)
    assert len(seed_rows)==3*len(bykey) and len(point_rows)==len(seed_rows)*30
    save(out/'counts.json',info);return summary,point_rows
def figures(summ,rows,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],'mathtext.fontset':'stix','font.size':10.5,'axes.linewidth':.85,'xtick.direction':'in','ytick.direction':'in','xtick.top':True,'ytick.right':True,'legend.frameon':False,'pdf.fonttype':42,'ps.fonttype':42})
    colors={'VQE':'#205F98','FCI':'#A8442A'};markers={30:'o',3:'s'};line={30:'-',3:'--'}
    primary=[q for q in summ if q['analysis']=='primary' and q['layout']=='grid']
    three=next(q for q in summ if q['analysis']=='interior_nodes' and q['layout']=='trim10_anchor' and q['n_val']==3 and q['n_train']==3)
    figs,axes=plt.subplots(1,2,figsize=(9.2,3.9))
    for ax,field,lab,tag in zip(axes,['worst_seed_RMSE_mHa','worst_point_mHa'],['Largest per-seed test RMSE (mHa)','Largest single-point error (mHa)'],['(a)','(b)']):
        for nv in [30,3]:
            rr=sorted([x for x in primary if x['n_val']==nv],key=lambda a:a['n_train'])
            for ref in ['VQE','FCI']:
                ax.plot([v['n_train'] for v in rr],[v[ref+'_'+field] for v in rr],line[nv],color=colors[ref],marker=markers[nv],mfc=('white' if nv==30 else colors[ref]),ms=4.0,lw=1.0,label=f'{ref}, {nv} validation')
        ax.scatter([3],[three['FCI_'+field]],s=82,marker='*',c='#73447f',edgecolors='white',linewidths=.55,zorder=6,label='FCI, 3 interior + 3 validation')
        ax.set(yscale='log',ylim=(.025,80),xlim=(.6,16.5),xticks=[1,2,3,4,5,6,8,10,12,14,16],ylabel=lab,xlabel='Number of LiH training geometries')
        ax.axhline(1,color='.35',lw=.85,ls=(0,(3,3)),zorder=0);ax.text(.965,.945,tag,va='top',ha='right',transform=ax.transAxes,fontweight='bold',fontsize=12)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v,pos:'%g'%v))
    h,l=axes[0].get_legend_handles_labels();figs.legend(h,l,ncol=3,loc='upper center',bbox_to_anchor=(.52,1.02),handlelength=1.75,columnspacing=1.8)
    figs.subplots_adjust(left=.079,right=.985,top=.81,bottom=.16,wspace=.25)
    for e in ['png','pdf']:figs.savefig(out/('LiH_631Gstar_training_size.'+e),dpi=270,bbox_inches='tight',pad_inches=.06)
    plt.close(figs)
    f,axes=plt.subplots(1,2,figsize=(9.2,3.6),sharey=True)
    entries=[(3,3,'#a04629','v','3 end-spanning + 3 val'),(3,3,'#2d7893','^','3 interior + 3 val'),(3,4,'#79538f','D','4 train + 3 val'),(3,5,'#293f96','o','5 train + 3 val'),(30,16,'#3c6445','s','16 train + 30 val')]
    for ax,ref,tag in zip(axes,REFS,['(a) VQE','(b) FCI']):
        for nv,k,c,mk,legend in entries:
            key=three['fit_key'] if 'interior' in legend else next(j['fit_key'] for j in primary if (j['n_val'],j['n_train'])==(nv,k))
            rr=[j for j in rows if j['fit_key']==key];Rs=sorted(set(j['R_A'] for j in rr));maxerrs=[max(abs(j['QCML_minus_'+ref+'_mHa']) for j in rr if j['R_A']==r) for r in Rs]
            ax.plot(Rs,maxerrs,color=c,marker=mk,ms=3.1,mfc='white',lw=1.0,label=legend)
        ax.set(yscale='log',xlim=(.80,2.81),xticks=[.9,1.3,1.7,2.1,2.5,2.75],xlabel=r'Li–H distance ($\mathregular{\AA}$)');ax.axhline(1,color='.4',lw=.85,ls='--',zorder=0)
        ax.text(.965,.955,tag,ha='right',va='top',transform=ax.transAxes,fontweight='bold',fontsize=11)
    axes[0].set_ylabel('Max. absolute error over seeds (mHa)');axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v,pos:'%g'%v))
    h,l=axes[0].get_legend_handles_labels();f.legend(h,l,loc='upper center',bbox_to_anchor=(.51,1.035),ncol=3,handlelength=1.7);f.subplots_adjust(left=.078,right=.985,top=.81,bottom=.165,wspace=.08)
    for e in ['png','pdf']:f.savefig(out/('LiH_631Gstar_error_by_bond_length.'+e),dpi=260,bbox_inches='tight',pad_inches=.06)
    plt.close(f)
    f,axes=plt.subplots(1,2,figsize=(9.2,3.5),sharey=True)
    for ax,nv,tag in zip(axes,[30,3],['(a) 30 validation geometries','(b) 3 validation geometries']):
        xx=sorted((q for q in summ if q['analysis']=='third_point_or_interior_pair' and q['n_val']==nv and q['n_train']==3),key=lambda q:float(q['train_R_A'].split(';')[1]))
        for ref,mk in zip(REFS,['o','s']):
            ax.plot([float(q['train_R_A'].split(';')[1]) for q in xx],[q[ref+'_worst_seed_RMSE_mHa'] for q in xx],color=colors[ref],ms=4,marker=mk,ls='-' if ref=='VQE' else '--',mfc='white',lw=1.1,label=f'Relative to {ref}')
        ax.axhline(1,color='.35',ls=':',lw=.9,zorder=0);ax.set(xlabel=r'Interior training distance ($\mathregular{\AA}$)',xticks=[.9,1.2,1.5,1.8,2.1,2.4,2.65]);ax.set_title(tag,loc='left',fontsize=10.5)
    axes[0].set_ylabel('Largest per-seed test RMSE (mHa)');h,l=axes[0].get_legend_handles_labels();f.legend(h,l,loc='upper center',bbox_to_anchor=(.52,1.025),ncol=2);f.subplots_adjust(left=.078,right=.985,top=.84,bottom=.168,wspace=.08)
    for e in ['png','pdf']:f.savefig(out/('LiH_631Gstar_three_point_sensitivity.'+e),dpi=255,bbox_inches='tight',pad_inches=.06)
    plt.close(f)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,default=ROOT/'runs');p.add_argument('--out',type=Path,default=ROOT/'results');a=p.parse_args();s,g=collect(a.runs,a.out);figures(s,g,a.out)
