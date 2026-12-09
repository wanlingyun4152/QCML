#!/usr/bin/env python3
"""Publish all controls, all seeds, and both physical reference comparisons."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator,LogLocator,NullFormatter,ScalarFormatter

BASE=Path(__file__).resolve().parent;OUT=BASE/'comparison';FIG=OUT/'figure/SI_figure'
METHODS=['finetune','scratch_all_layers','scratch_matched']
NAMES={'finetune':'Fine-tuning','scratch_all_layers':'Scratch, all layers','scratch_matched':'Scratch, matched schedule'}
COLORS=['#505050','#d62728','#1f77b4'];MARKERS=['s','o','^']
METHOD_COLORS={'finetune':'#1f77b4','scratch_all_layers':'#d62728','scratch_matched':'#2b8c4b'}
TASKS=['lih_631gstar','n2'];TITLES={'lih_631gstar':'LiH/UCCSD, 6-31G*','n2':'N$_2$/UCCSD, STO-3G, CAS(10e, 8o)'}


def rows(path):return list(csv.DictReader(Path(path).open()))
def table(path,records,delimiter=','):
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]),delimiter=delimiter);w.writeheader();w.writerows(records)
def number(r,key):return float(r[key])
def export(fig,name):
    for fmt in ['png','pdf','svg']:fig.savefig(FIG/(name+'.'+fmt),dpi=350,facecolor='white')
    plt.close(fig)


def main():
    assert json.loads((OUT/'status.json').read_text())['status']=='COMPLETE'
    FIG.mkdir(parents=True,exist_ok=True)
    all_points=rows(OUT/'all_test_points.csv');metrics=rows(OUT/'per_seed_metrics.csv');summary=rows(OUT/'summary.csv')
    refs=rows(OUT/'reference/fci_vqe_comparison.csv');refsummary=[]
    plt.rcParams.update({'font.family':'Liberation Sans','font.size':10.5,'axes.labelsize':12,'axes.linewidth':1.1,
        'xtick.direction':'in','ytick.direction':'in','xtick.top':True,'ytick.right':True,
        'xtick.major.size':4.6,'ytick.major.size':4.6,'xtick.minor.size':2.5,'ytick.minor.size':2.5,
        'legend.frameon':False,'legend.fontsize':9,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})
    for task in TASKS:
        block=[r for r in refs if r['task']==task];delta=np.array([number(r,'VQE_minus_FCI_mHa') for r in block])
        refsummary.append({'task':task,'n_test':len(block),'reference_type':block[0]['reference_type'],
            'VQE_vs_FCI_energy_RMSE_mHa':float(np.sqrt(np.mean(delta**2))),
            'VQE_vs_FCI_max_abs_mHa':float(np.max(abs(delta))),
            'minimum_VQE_FCI_fidelity':min(number(r,'fidelity_VQE_to_FCI') for r in block),
            'maximum_FCI_residual_norm_Eh':max(number(r,'FCI_residual_norm_Eh') for r in block)})
    table(OUT/'VQE_reference_summary.csv',refsummary)
    for method in METHODS:
        fig=plt.figure(figsize=(10.6,8.0),layout='constrained');fig.suptitle(NAMES[method],fontsize=12)
        grid=fig.add_gridspec(3,2,height_ratios=[1,1,1.65],hspace=.035,wspace=.04)
        for col,task in enumerate(TASKS):
            axv=fig.add_subplot(grid[0,col]);axf=fig.add_subplot(grid[1,col],sharex=axv);axe=fig.add_subplot(grid[2,col],sharex=axv)
            block=sorted([r for r in refs if r['task']==task],key=lambda r:number(r,'R_angstrom'))
            R=np.array([number(r,'R_angstrom') for r in block]);ef=np.array([number(r,'E_FCI_Eh') for r in block]);ev=np.array([number(r,'E_VQE_Eh') for r in block])
            label='FCI' if task=='lih_631gstar' else 'CASCI'
            axe.plot(R,ef,color='black',linewidth=1.5,label=label,zorder=2)
            axe.plot(R,ev,color='.6',linewidth=1.25,linestyle='--',label='VQE',zorder=3)
            axf.semilogy(R,1000*abs(ev-ef),color='black',linestyle='--',linewidth=1.3,label='VQE vs '+label)
            for seed in range(3):
                selected=sorted([r for r in all_points if r['task']==task and r['method']==method and int(r['seed'])==seed],key=lambda r:number(r,'R_angstrom'))
                assert np.array_equal(R,np.array([number(r,'R_angstrom') for r in selected]))
                predicted=np.array([number(r,'E_QCML_Eh') for r in selected])
                dv=np.array([abs(number(r,'QCML_minus_VQE_mHa')) for r in selected]);df=np.array([abs(number(r,'QCML_minus_FCI_mHa')) for r in selected])
                assert np.all(dv>0) and np.all(df>0)
                style={'color':COLORS[seed],'marker':MARKERS[seed],'markersize':3.8,'markerfacecolor':'none','markeredgewidth':.9,'linewidth':1.05}
                axv.semilogy(R,dv,label='Seed %d'%seed,**style)
                axf.semilogy(R,df,label='QCML, seed %d'%seed,**style)
                axe.plot(R,predicted,label='QCML, seed %d'%seed,zorder=4+seed,**style)
            axv.set_title(TITLES[task],fontsize=11.5,pad=10)
            axv.text(.015,1.055,'(%s)'%chr(97+col),transform=axv.transAxes,fontweight='bold',fontsize=12,va='bottom')
            axv.set_ylabel('|QCML − VQE| (mHa)');axf.set_ylabel('|Energy − '+label+'| (mHa)');axe.set_ylabel('Energy (Ha)');axe.set_xlabel('Bond length (Å)')
            axv.legend(loc='upper right',fontsize=8.5,ncol=3,handlelength=1.4,columnspacing=.7)
            axf.legend(loc='upper right' if task=='lih_631gstar' else 'lower right',fontsize=8,ncol=2,handlelength=1.5,columnspacing=.6)
            axe.legend(loc='upper right' if task=='lih_631gstar' else 'upper left',fontsize=8.5,labelspacing=.25,handlelength=1.8)
            for ax in [axv,axf]:
                ax.tick_params(labelbottom=False);ax.yaxis.set_major_locator(LogLocator(base=10));ax.yaxis.set_minor_locator(LogLocator(base=10,subs=np.arange(2,10)*.1));ax.yaxis.set_minor_formatter(NullFormatter())
                ax.margins(y=.2)
            for ax in [axv,axf,axe]:ax.xaxis.set_minor_locator(AutoMinorLocator(2))
            axe.yaxis.set_major_formatter(ScalarFormatter(useOffset=False));axe.ticklabel_format(axis='y',style='plain',useOffset=False);axe.yaxis.set_minor_locator(AutoMinorLocator(2))
            span=float(np.ptp(ef));axe.set_ylim(min(ef.min(),ev.min())-.08*span,max(ef.max(),ev.max())+.18*span)
            axe.set_xlim((.8,2.81) if task=='lih_631gstar' else (.95,3.55))
        export(fig,method+'_PES_FCI_VQE')
    fig,axes=plt.subplots(2,2,figsize=(10.4,6.6),layout='constrained')
    for col,task in enumerate(TASKS):
        for row,reference in enumerate(['VQE','FCI']):
            ax=axes[row,col];key='energy_RMSE_vs_%s_mHa'%reference
            lower=0.
            for j,method in enumerate(METHODS):
                vals=np.array([number(r,key) for r in metrics if r['task']==task and r['method']==method])
                lower=min(lower,float(vals.mean()-vals.std(ddof=1)))
                ax.bar(j,vals.mean(),width=.60,color=METHOD_COLORS[method],alpha=.65,edgecolor='black',linewidth=.8,
                       yerr=vals.std(ddof=1),capsize=3,error_kw={'linewidth':1})
                ax.scatter(j+np.array([-.13,0,.13]),vals,marker='o',s=20,facecolors='white',edgecolors='black',linewidths=.8,zorder=4)
            if reference=='FCI':
                baseline=next(r for r in refsummary if r['task']==task)['VQE_vs_FCI_energy_RMSE_mHa']
                ax.axhline(baseline,color='.4',linestyle='--',linewidth=1,label='VQE reference');ax.legend(loc='lower right',bbox_to_anchor=(1.0,1.005),fontsize=8)
            ax.set_xticks(range(3),['Fine-tune','Scratch\nall layers','Scratch\nmatched'])
            refname='CASCI' if task=='n2' and reference=='FCI' else reference
            ax.set_ylabel('RMSE vs '+refname+' (mHa)');ax.set_title(TITLES[task] if row==0 else '',fontsize=11)
            ax.set_ylim(bottom=lower*1.3 if lower<0 else 0);ax.yaxis.set_minor_locator(AutoMinorLocator(2))
            ax.text(.025,.96,'(%s)'%chr(97+row*2+col),transform=ax.transAxes,va='top',fontweight='bold')
    export(fig,'energy_RMSE_comparison')
    fig,axes=plt.subplots(1,2,figsize=(10.4,3.8),layout='constrained')
    for ax,task in zip(axes,TASKS):
        for method in METHODS:
            for seed in range(3):
                folder=(BASE/'finetune' if method=='finetune' else OUT/method)/task/('seed%d'%seed)
                hist=list(csv.DictReader((folder/'history.tsv').open(),delimiter='\t'))
                ax.semilogy([int(r['epoch']) for r in hist],[float(r['validation_MSE']) for r in hist],color=METHOD_COLORS[method],alpha=.65,linewidth=1,
                            label=NAMES[method] if seed==0 else None)
        ax.set_xlabel('Epoch');ax.set_ylabel('Validation parameter MSE');ax.set_title(TITLES[task],fontsize=11)
        ax.legend(loc='upper right',fontsize=8.5);ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    export(fig,'validation_loss_comparison')
    text='# FCI、VQE与QCML对照结果\n\n'
    text+='本批补充计算使用与原微调完全相同的数据快照、数值特征定义、归一化、目标输出和构型划分。LiH为16/30/30，N2为35/9/9（训练/验证/测试）。全部三种子、全部测试点均保留。\n\n'
    text+='| 任务 | 方法 | 相对VQE能量RMSE / mHa | 相对FCI或CASCI能量RMSE / mHa |\n|---|---|---:|---:|\n'
    for r in summary:
        text+='| %s | %s | %.5f ± %.5f | %.5f ± %.5f |\n'%('LiH/6-31G*' if r['task']=='lih_631gstar' else 'N2',NAMES[r['method']],number(r,'mean_energy_RMSE_vs_VQE_mHa'),number(r,'sample_sd_energy_RMSE_vs_VQE_mHa'),number(r,'mean_energy_RMSE_vs_FCI_mHa'),number(r,'sample_sd_energy_RMSE_vs_FCI_mHa'))
    text+='\n均值与样本标准差按三个seed的RMSE计算，未将三模型合成为一个波函数或挑选测试表现最好的seed。\n\n'
    text+='## VQE参考质量\n\n| 任务 | VQE相对FCI/CASCI RMSE / mHa | 最大误差 / mHa | 最低保真度 |\n|---|---:|---:|---:|\n'
    for r in refsummary:text+='| %s | %.6f | %.6f | %.9f |\n'%(r['task'],r['VQE_vs_FCI_energy_RMSE_mHa'],r['VQE_vs_FCI_max_abs_mHa'],r['minimum_VQE_FCI_fidelity'])
    fine_env=json.loads((BASE/'finetune/lih_631gstar/seed0/environment.json').read_text())
    scratch_env=json.loads((OUT/'scratch_all_layers/lih_631gstar/seed0/environment.json').read_text())
    environments={'fine_tuning':fine_env,'scratch_controls':scratch_env,
        'same_python_version':fine_env['python']==scratch_env['python'],
        'same_torch_version':fine_env['torch']==scratch_env['torch']}
    (OUT/'environment_comparison.json').write_text(json.dumps(environments,indent=2)+'\n')
    text+='''
LiH参考为16个空间轨道、4电子的全轨道FCI。N2参考为同一冻结芯哈密顿量下的CAS(10e,8o)精确活性空间FCI，即CASCI；不是完整STO-3G轨道空间的FCI。参考积分与轨道顺序与VQE标签、QCML评估完全一致。保存的FCI态经过完整固定电子扇区最低根Lanczos复核，残差和参考哈希逐点保存。

## 两类从头训练对照

- Scratch, matched schedule：所有网络参数随机初始化，保留微调的50轮头部热身、主干学习率10^-4、新参数学习率10^-3、其余优化和选模设置。该组是固定优化流程下的初始化消融。
- Scratch, all layers：所有参数随机初始化，从第一轮训练全部参数，统一学习率10^-3，其余设置一致。这是常规从头训练对照。
- 两组均最多3000轮、至少1000轮、600轮未改善可早停；只依据验证参数MSE选择权重。初始化seed、头部初始化和样本顺序规则均沿用原实现。12次随机初始化的主干张量哈希与对应微调记录中“复制预训练权重之前”的随机主干哈希逐一一致。

'''
    for task in TASKS:
        f=next(r for r in summary if r['task']==task and r['method']=='finetune')
        s=next(r for r in summary if r['task']==task and r['method']=='scratch_all_layers')
        text+='%s：微调相对VQE的平均能量RMSE为%.6f mHa；常规从头训练为%.6f mHa。\n\n'%(task,number(f,'mean_energy_RMSE_vs_VQE_mHa'),number(s,'mean_energy_RMSE_vs_VQE_mHa'))
    text+='''固定微调优化流程时的初始化消融与常规从头训练是两个不同对照，应分别报告，不能用前者代替所有从头训练方案。微调的精度优势需要按任务和优化设置判断。

N2的VQE参考相对CASCI的RMSE为14.144 mHa，明显大于各学习方法的参数预测所引入的附加误差。QCML能复现该UCCSD势能面，但不会自动消除VQE参考态相对精确参考的差异。LiH则同时具有较小的VQE参考误差和预测误差。

## 误差与保真度

逐点保留三种有符号能量差：QCML−VQE、VQE−FCI、QCML−FCI。它们满足逐点加法关系；RMSE通常不能直接相加。每个QCML预测态同时计算相对VQE和相对FCI/CASCI的保真度。没有进行预测后的VQE优化，没有插值振幅或删除误差较大的点。

## 环境与复现

'''
    text+='原微调环境：Python %s、NumPy %s、PyTorch %s。随机初始化补充计算环境：Python %s、NumPy %s、PyTorch %s。\n\n'%(fine_env['python'],fine_env['numpy'],fine_env['torch'],scratch_env['python'],scratch_env['numpy'],scratch_env['torch'])
    text+='''全部方法的物理能量和保真度在同一评估环境重新计算，微调检查点能复现已保存预测。环境信息完整保存在environment_comparison.json；如训练版本不同，应称为固定数据、网络和选模协议的补充对照。随包run.sh可在原liujie_rebuild环境复现。不同环境记录的训练秒数不用于计算加速比。

图中曲线对应当前保存的30个LiH和9个N2测试构型；连线作视觉引导，不代表额外计算点。figure/SI_figure中提供PNG、PDF和SVG。summary.csv、per_seed_metrics.csv、all_test_points.csv和reference/fci_vqe_comparison.csv分别保存跨种子统计、逐seed指标、全部351组预测物理评估和39个参考态比较。各seed目录含best/last权重、完整loss历史和选模记录。
'''
    (OUT/'results_zh.md').write_text(text)
    english=('All methods use identical target data, descriptor definitions, source normalization, output dimensions, and training/validation/test splits. '
        'LiH uses 16/30/30 geometries and N2 uses 35/9/9. In addition to the original fine-tuning runs, two random-initialization controls were evaluated: '
        'a matched optimization schedule and a conventional all-layer schedule with learning rate 0.001 from the first epoch. '
        'Checkpoints were selected exclusively by validation parameter MSE. All three seeds and all held-out geometries were retained.\n\n')
    for r in summary:
        english+='%s, %s: energy RMSE relative to VQE = %.5f ± %.5f mHa; relative to %s = %.5f ± %.5f mHa.\n'%(
            r['task'],NAMES[r['method']],number(r,'mean_energy_RMSE_vs_VQE_mHa'),number(r,'sample_sd_energy_RMSE_vs_VQE_mHa'),
            'full-orbital FCI' if r['task']=='lih_631gstar' else 'CASCI',number(r,'mean_energy_RMSE_vs_FCI_mHa'),number(r,'sample_sd_energy_RMSE_vs_FCI_mHa'))
    english+='\nUncertainties are sample standard deviations across three seed-specific RMSEs. Training environment records are included in environment_comparison.json; the supplied workflow enables repetition in the original liujie_rebuild environment. No inference-time VQE optimization was performed.\n'
    (OUT/'results_en.txt').write_text(english)
    (OUT/'captions_en.txt').write_text('''Figures 1–3. Potential-energy curves and error decomposition for fine-tuning, conventional all-layer training from scratch, and random initialization with the matched fine-tuning schedule, respectively. Left: LiH/UCCSD in 6-31G*. Right: N2/UCCSD in STO-3G with a CAS(10e,8o) active space. Top row: absolute QCML energy errors relative to matched VQE states. Middle row: absolute QCML errors relative to the exact reference, together with the VQE reference errors. Bottom row: exact-reference, VQE and QCML total energies. The exact reference is full-orbital FCI for LiH and active-space FCI (CASCI) for N2. All three seeds and all 30 LiH or nine N2 test geometries are shown. Lines connect evaluated geometries as guides to the eye.

Figure 4. Held-out energy RMSE relative to VQE (top) and the exact FCI/CASCI reference (bottom). Bars and error bars show the mean and sample standard deviation of the three seed-specific RMSEs; open points show individual seeds. Dashed lines mark the VQE reference RMSE relative to FCI/CASCI.

Figure 5. Validation parameter-MSE histories for all three seeds of each training method. Checkpoints are selected by validation MSE; test energies and FCI/CASCI information are not used in model selection.
''')
    print('REPORT_AND_FIGURES_READY',OUT)


if __name__=='__main__':main()
