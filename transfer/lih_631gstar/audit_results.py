"""Build the accompanying narrative only after all curves have been validated."""
from pathlib import Path
import csv,ast,json,sys,shutil
from collections import defaultdict
import numpy as np
study=Path(__file__).resolve().parent;res=study/'results'
def readcsv(f):
 with f.open(encoding='utf-8') as fp:return list(csv.DictReader(fp))
s=readcsv(res/'LiH_631Gstar_sample_size.csv');seed=readcsv(res/'by_seed.csv');pt=readcsv(res/'by_geometry.csv')
gp=defaultdict(list)
for row in pt:gp[(row['fit_key'],row['seed'])].append(row)
def g(nv,n,layout='grid'):return next(r for r in s if r['analysis']=='primary' and r['n_val']==str(nv) and r['n_train']==str(n) and r['layout']==layout)
def x(r,k):return float(r[k])
for row in seed:
 v=gp[(row['fit_key'],row['seed'])]
 assert len(v)==30 and min(float(q['R_A']) for q in v)==0.86 and max(float(q['R_A']) for q in v)==2.75
 for ref in ['FCI','VQE']:
  signed=np.array([1000*(float(t['E_QCML_Ha'])-float(t['E_'+ref+'_Ha'])) for t in v])
  assert np.allclose([float(t['QCML_minus_'+ref+'_mHa']) for t in v],signed,atol=1e-8,rtol=0)
  assert abs(np.sqrt(np.mean(signed*signed))-x(row,ref+'_RMSE_mHa'))<1e-9
def ok(r,kind,th=1):
 suffix={'rmse':'_worst_seed_RMSE_mHa','point':'_worst_point_mHa'}[kind];return all(x(r,ref+suffix)<=th for ref in ['VQE','FCI'])
def fmt(r,ref):
 return '%.4f ± %.4f'%(x(r,ref+'_mean_RMSE_mHa'),x(r,ref+'_sd_over_seeds_mHa'))
def mini(nv,lay,kind,th=1.0):
 ids=[int(r['n_train']) for r in s if r['analysis']=='primary' and r['layout']==lay and int(r['n_val'])==nv and ok(r,kind,th)];return min(ids) if ids else None
def note3(nv):
 triples=[r for r in s if r['analysis']=='third_point_or_interior_pair' and int(r['n_val'])==nv and int(r['n_train'])==3]
 triples.sort(key=lambda r:float(r['train_R_A'].split(';')[1]))
 assert len(triples)==14
 good=[float(r['train_R_A'].split(';')[1]) for r in triples if ok(r,'rmse')]
 goodpoint=[float(r['train_R_A'].split(';')[1]) for r in triples if ok(r,'point')]
 best=min(triples,key=lambda r:max(x(r,'VQE_worst_seed_RMSE_mHa'),x(r,'FCI_worst_seed_RMSE_mHa')))
 return good,goodpoint,best
tri30,trp30,b30=note3(30);tri3,trp3,b3=note3(3)
one=[r for r in s if r['analysis']=='primary' and r['layout'].startswith('single_')];assert len(one)==16
checks={'actual_fits':len(seed),'distinct_settings':len(gp)//3,'actual_test_predictions':len(pt),'training_pool':16,'val3_R_A':[.92,1.98,2.79],'test_geometries':30,'fixed30_singletons_passing_both_refs_dE_RMSE_1mHa':sum(ok(r,'rmse') for r in one),'third_distance_A_passing_both_refs_each_seed_RMSE':{'val30':tri30,'val3':tri3},'third_distance_A_passing_both_refs_every_point':{'val30':trp30,'val3':trp3},'primary_min_train_for_both_refs':{}}
for nv in (3,30):
 for rule in ('nested','grid'):
  checks['primary_min_train_for_both_refs'][f'v{nv}_{rule}']={str(th)+'mHa_'+kind:mini(nv,rule,kind,th) for th in (1.,.1) for kind in ['rmse','point']}
interior_rows=[r for r in s if r['analysis']=='interior_nodes']
checks['interior_designs_passing_both_refs']={f"v{nv}_{kind}":[{'n_train':int(r['n_train']),'layout':r['layout'],'train_R_A':r['train_R_A'],'worst_FCI_RMSE_mHa':x(r,'FCI_worst_seed_RMSE_mHa'),'worst_FCI_point_mHa':x(r,'FCI_worst_point_mHa')} for r in interior_rows if int(r['n_val'])==nv and ok(r,kind)] for nv in (30,3) for kind in ('rmse','point')}
(res/'threshold_audit.json').write_text(json.dumps(checks,indent=2))
lines=['# LiH/UCCSD，6-31G*：训练构型数与精度','',
'当前稿件所用基准：17 任务预训练 Transformer → LiH/UCCSD, 6-31G* 单独微调。原划分为 16 个训练、30 个验证、30 个测试构型。扫描 0.80–2.80 Å；按原划分完整保留 0.86–2.75 Å 的全部 30 个测试构型。此处是神经网络微调，不进行微扰展开，也不在预测点做 VQE 再优化。','',
'## 可以怎样选择训练点','',
'如果只需少量目标标签，建议采用 5 个训练键长（0.80、1.26、1.86、2.33、2.80 Å）和 3 个选模型用的验证键长（0.92、1.98、2.79 Å）。这是 8 个不同的目标 VQE 构型，三种子共用。用于事后测试的 30 个 VQE/FCI 参考不计入拟合成本。这里的少样本方案复用了已有目标标签和源模型；8 个构型并非原数据集历史上只算过 8 次 VQE。','',
'下表使用覆盖两端的近等距训练点。RMSE 先对每个种子的 30 个测试几何计算，再对种子 0、1、2 求平均和样本标准差。最后两列取三种子和全部几何的最大绝对误差；这些是每个种子上相同的 30 个构型，不是 90 个相互独立的测试构型。所有误差单位均为 mHa。','',
'| 训练 + 验证 | 相对 VQE 的 RMSE | 相对同基组 FCI 的 RMSE | VQE 最大点误差 | FCI 最大点误差 |','|---|---:|---:|---:|---:|']
for nv,n in [(30,3),(30,4),(30,5),(30,10),(30,16),(3,3),(3,4),(3,5),(3,6),(3,8)]:
 r=g(nv,n);lines.append('| %d + %d | %s | %s | %.4f | %.4f |'%(n,nv,fmt(r,'VQE'),fmt(r,'FCI'),x(r,'VQE_worst_point_mHa'),x(r,'FCI_worst_point_mHa')))
v=g(3,5);lines+=['',f'5+3 方案相对同基组 FCI，最短/最长测试键长处跨种子的最大绝对误差分别为 {x(v,"FCI_short_end_max_abs_mHa"):.4f} 和 {x(v,"FCI_long_end_max_abs_mHa"):.4f} mHa；全局最大误差在 {x(v,"FCI_worst_point_R_A"):.2f} Å（seed {v["FCI_worst_point_seed"]}）。这一组对 VQE、FCI 的最低态保真度为 {x(v,"VQE_lowest_fidelity"):.7f}、{x(v,"FCI_lowest_fidelity"):.7f}。','',
'## 三个点的问题：第三个键长放在哪里','',
'从原 16 个候选训练构型中取点。常规的两种取法在 k=2、3 时相同：两端 0.80、2.80 Å，加与几何中点最近的训练构型 1.86 Å。它们在 k≥4 时才逐渐分开。因此另将两端固定，枚举其余 14 个候选位置作为唯一内点；也专门检查了 1.5475 Å 这个常用近均衡键长。另测两组两点内插式设计（区间的 10%–90% 与 25%–75%，匹配最近的实际训练点），以及原 30 验证协议下全部 16 种可能的单点。']
for nv,gg,gp0,bb in [(30,tri30,trp30,b30),(3,tri3,trp3,b3)]:
 detail=', '.join(f'{i:g}' for i in gg) if gg else '无'; dp=', '.join(f'{i:g}' for i in gp0) if gp0 else '无';lines+=['',f'固定 {nv} 个验证点时：两种参照下三个种子 RMSE 均不超过 1 mHa 的内点（Å）：{detail}；所有种子、所有测试点都在 1 mHa 内的内点：{dp}。枚举中表现最好的内点（按两参照和三种子中的最大 RMSE）为 {bb["train_R_A"].split(";")[1]} Å，相对 VQE / FCI 的最差种子 RMSE 为 {x(bb,"VQE_worst_seed_RMSE_mHa"):.4f} / {x(bb,"FCI_worst_seed_RMSE_mHa"):.4f} mHa。']
for nv in (30,3):
 good=[r for r in interior_rows if int(r['n_val'])==nv and ok(r,'rmse')]
 pgood=[r for r in interior_rows if int(r['n_val'])==nv and ok(r,'point')]
 tested=[r for r in interior_rows if int(r['n_val'])==nv]
 desc='；'.join(f"{r['layout']} ({r['train_R_A']} Å)" for r in good) if good else '无'
 pd='；'.join(f"{r['layout']} ({r['train_R_A']} Å)" for r in pgood) if pgood else '无'
 lines+=['',f'另以只取内部键长的 Chebyshev / Gauss–Legendre 双点与三点等设计为敏感性分析（{len(tested)} 种布局）。验证点数 {nv}：两种参照和三个种子均满足 RMSE ≤ 1 mHa 的布局：{desc}；每个测试点的绝对误差也在 1 mHa 内的布局：{pd}。']
lines+=['','三点内点扫描是选点敏感性分析；若从扫描结果反选最佳内点，就不能把完成整个扫描的工作量当作只计算了三个未知的 VQE 标签。阈值是对本次封闭壳层体系、指定 ansatz、划分、三个源种子和取点规则的描述。没有穷举全部不含端点的二点/三点组合。','',
'## 训练与物理评价','',
'对相同网络种子，从各自原始的 17 任务 checkpoint 独立开始。保留 LiH 分子编码、原 14 维特征、源归一化及输入嵌入；换 434 维输出头。偏置只用该子集的训练振幅。训练采用原来的 50 轮接口热身、随后全层微调；训练点按实际键长与给定规则匹配。各方案均未用测试标签选权重或调整学习率；文中对不同布局表现的比较是回顾性的。普通近等距设计将目标位置映射到最近的可用训练键长；另一种规则从两端开始，逐步加入距已有集合最远的训练构型；平局取较短键长。一点时对照分别取最接近扫描中点和 1.55 Å 的构型。','',
'原方案固定 30 个验证点，以验证振幅 MSE 选 checkpoint。另一个方案仅使用预先按几何选出的三个验证键长进行调度、早停与 checkpoint 选择。所有组最终使用同一批 30 个测试构型，只作评价。一个 VQE 构型同时给出 434 个振幅；多个种子复用同一份标签。','',
'所有能量和保真度都由预测振幅直接构态计算。16 个空间轨道、4 个电子，在 2α/2β 的 14,400 维行列式扇区用同一 UCCSD 生成元的单指数。按相同轨道约定和 Hamiltonian 分别重建 VQE 态，读取并检验同一基组的 FCI 本征态。输入基于积分重新计算能量，没有把振幅或能量在键长上插值。原 16+30 的三种子训练复现了存档的最佳轮数和逐项测试振幅；相对 VQE、FCI 的 RMSE 均复现 SI 表 S6。','',
'## 文件与运行','',
'结果表 results/LiH_631Gstar_sample_size.csv 含所有配置及两种参照的均值、样本 SD、最差种子、最差点、两端和保真度；geometries.csv 列出所有实际训练和验证键长。by_seed.csv、by_geometry.csv 给出按唯一设置和种子去重的结果；test_amplitudes.npz 含全部 30 点的 434 维预测及参考振幅。相同的训练与验证子集算一次，各布局经 fit_key 对应。published16/ 是原 16 点实验的核对材料。selected_models/ 另附推荐 5+3 与内点 3+3 方案的每个种子权重和选点记录；source17/ 是微调的初始化。','',
'矢量图与 PNG：LiH_631Gstar_training_size（覆盖两端的近等距训练，星形另标出 3 个内点训练、3 个验证点时对 FCI 的结果；左为各自种子曲线 RMSE 的最大值，右为几何/种子上的最大绝对误差）；LiH_631Gstar_error_by_bond_length（在全部键长上的逐点误差）；LiH_631Gstar_three_point_sensitivity（三点内点位置的影响）。','',
'在本目录运行以下命令；每个 worker 使用一个 CPU 线程，可调整并行数。需 Python、NumPy、PyTorch、SciPy、PySCF、Matplotlib。','',
'~~~bash','python physics.py verify','python run_study.py --workers 4','python geometry_checks.py --workers 4','python interior_checks.py --workers 4','python physics.py score --workers 4','python summarize.py','~~~','',
'只重复 5+3 的近等距案例：','',
'~~~bash','python run_study.py --validation 3 --n 5 --layout grid --workers 3','python physics.py score --workers 3','~~~','',
'分析另附可粘贴的英文 SI 段落及图注；现有主文、SI 和回信均未修改。']
(study/'README_zh.md').write_text('\n'.join(lines)+'\n')
p4=g(3,4);p5=g(3,5);p16=g(30,16)
r3=next(r for r in interior_rows if r['n_train']=='3' and r['n_val']=='3' and r['layout']=='trim10_anchor')
tex='''%% Optional paragraph for the LiH/6-31G* subsection; the main text and existing SI are unchanged.
For LiH/UCCSD in the 6-31G* basis, we fine-tuned each of the three
17-task pretrained Transformers using subsets of the original 16 training
geometries. We retained all 14 input features, the source normalization and
input embeddings, and predicted 434 UCCSD amplitudes. With five training
distances (0.80, 1.26, 1.86, 2.33 and 2.80~\\AA{}) and three validation
distances (0.92, 1.98 and 2.79~\\AA{}), the energy RMSE over all 30 held-out
geometries was $%.4f\\pm%.4f$~mHa relative to VQE and $%.4f\\pm%.4f$~mHa
relative to same-basis FCI (mean $\\pm$ sample standard deviation over three
seeds). The largest absolute errors across all three seeds and all test
geometries were %.4f and %.4f~mHa, respectively. Four near-uniform training
geometries also gave a sub-mHa RMSE for every seed, but the largest single-point
error against FCI was %.4f~mHa. With three interior training distances
(0.98, 1.5475, and 2.64~\\AA{}) and the same three validation geometries,
the largest per-seed RMSE was %.4f~mHa against VQE and %.4f~mHa against
FCI, whereas the largest absolute error against FCI was %.4f~mHa.
The original 16-training-geometry benchmark,
with 30 validation geometries, gave RMSEs of $0.03628\\pm0.01571$ and
$0.05638\\pm0.01529$~mHa relative to VQE and FCI, respectively.

%% Suggested caption:
%% LiH/UCCSD test errors in the 6-31G* basis as a function of the number of
%% near-uniform training geometries. (a) Largest of the three per-seed test
%% energy RMSEs; (b) largest absolute error over all test geometries and seeds.
%% Each model was evaluated at the same 30 held-out geometries, with no
%% further VQE optimization. Colors distinguish the VQE and same-basis FCI
%% references; line styles distinguish 30 and three validation geometries.
%% The star marks the three-interior-training-distance example relative to FCI.
'''%(x(p5,'VQE_mean_RMSE_mHa'),x(p5,'VQE_sd_over_seeds_mHa'),x(p5,'FCI_mean_RMSE_mHa'),x(p5,'FCI_sd_over_seeds_mHa'),x(p5,'VQE_worst_point_mHa'),x(p5,'FCI_worst_point_mHa'),x(p4,'FCI_worst_point_mHa'),x(r3,'VQE_worst_seed_RMSE_mHa'),x(r3,'FCI_worst_seed_RMSE_mHa'),x(r3,'FCI_worst_point_mHa'))
(study/'LiH_sample_size_SI.tex').write_text(tex)
print(json.dumps(checks,indent=1))
