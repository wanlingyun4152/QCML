# 论文与 SI：计算和源码入口

| 正文 / SI | 实际用的计算和源码 | 使用边界 |
|---|---|---|
| 正文 2.1–2.2，六分子 PES，SI S1、S2.1、S2.3；原文 Fig. 2 | `models/main17/nn.py`；`chemistry/historical_vqe/`；匹配基组的 FCI 核查与原图重建在 `chemistry/core_fci/` | 早期单个 17 任务模型，dropout 0.5；历史脚本先在拼接数据上拟合 scaler，再按记录作 20% 划分。`main17` 测试输入按该脚本重建。用于校正参照的代码不修改训练振幅标签。|
| 正文 2.1 架构对照、SI S2.2、Table S4 | `models/joint17/qcml.py`、`qrev/graphs.py`、`qrev/models.py`，`reporting/architecture/` | 17 个任务共用一个网络，每种架构三个种子。2777/605/605 为训练/验证/测试；Table S4 用 605 条**验证**记录，包内是另 605 条**测试**记录。GNN 在同样的 14 个描述符上增加了原子序数和原子间距离；不同 ansatz 不重新建网。|
| SI S1.3、S2.4/S2.5，振幅变化与误差 | `scripts/si_formulas.py`、`qrev/metrics.py`；轨道排序和相位在 `chemistry/n2_reference/reference/n2_benchmark.py` / `chemistry/lih_multistart/regauge/` | 同一任务的有效维度，`V_theta` 为逐维样本方差之和（分母 N−1）。S2.5 的能量和保真度局部展开是解析推导。|
| SI S2.6，加权／不加权（Table S5, Fig. S4）；Fig. S5 梯度裁剪 | `models/loss17/`；`reporting/plot_core_loss.py`；原始裁剪实现在 `models/main17/nn.py` | 这是独立于 Table S4 的 3×2 次损失实验，每次 3000 轮。加权的 pooled RMSE 较低；不加权的 sample-averaged MSE 较低。没有找到原梯度裁剪开关扫参的独立批处理脚本；原图不是这组新曲线。|
| 正文 2.3 H₂O 键角／H₆；Fig. 4、5 | 早期网络 `models/main17/`，历史 UCC 例程 `chemistry/historical_vqe/`；后续外部全振幅表的 H₆ 导入器见 `controls/initialization/source/QCML_Joint17_OriginalInputs_Finetune_v1/import_h6.py` | H₂O 键角为原模型直接预测；H₆/UCCGSD 是早期模型的 2–5 点微调。本次档案未定位原始 H₆ 逐点振幅表、该图的专用训练驱动，或原 H₂O 二维扫描驱动。后来的 H₆ 导入器不替代原实验。正文超参数扫描也只定位到选定模型源码。|
| 正文 N₂；SI S1.2、S3.1–S3.2、S3.4、Figs. S6/S8 | `chemistry/n2_reference/`（双 1s 核心冻结，活性空间 10e/8o）；`transfer/n2/run_one.py`、`run_size.py` 等 | 17 任务分组模型 → N₂ 微调；保留原输入定义，追加 N₂/H₆ 类别位；新建 135 维输出。最终选 10 个训练点、9 验证、9 测试。优化 VQE 为目标；代码内部用于构建/核对参照的 CASCI 不用作这组预测精度。|
| 正文 2.4；SI S1.2、S3.1、S3.3–S3.4、Figs. S7/S8 | `transfer/lih_631gstar/run_study.py`、`physics.py`；`chemistry/lih_multistart/` | 17 任务模型 → LiH/6-31G*；原 14 维输入、原缩放、原输入嵌入，替换 434 维输出。5 个训练点、3 验证，保留全部 30 测试点。图与主表只对比同构型的 VQE；未按误差筛点。通用大基组底层程序可以含其他基组选项，本发行版没有给出 cc-pVDZ 基准。|
| SI S3.4、Table S8 | `controls/initialization/controlled_comparison.py` 和 `source/`；同目录 `make_fci_reference.py` 供另行核对同基组 FCI | N₂ 35/9/9，LiH 16/30/30；预训练、随机初始化全层训练、随机初始化匹配日程逐组比较。结果不表示预训练在所有日程下都更好。|
| 正文 2.5 示意红外光谱；SI S4、Fig. S9 | 历史频谱的 `chemistry/historical_vqe/src_trans_md/spec.py`；长轨迹 `dynamics/lih_nve/run_nve.py`、`candidate/force_overlap_symmetry_only.py`、`state_bridge.py`；`reporting/plot_S9.py` | 正文保留原红外示意；S9 用最终力、2.5 a.u. 步长、3200 步／3201 帧、193.51 fs。`evidence/original_code/` 是构造并核对运行代码的历史输入，不是用于 S9 的力入口。|
| 正文 Fig. 3、SI S5.1–S5.4，规模和计时 | `scripts/si_formulas.py`、`scripts/benchmark_inference.py`、各训练入口；另有历史 `controls/earlier_cost/` 分项计时工具 | 2.6 s 对 4.5 天是训练后 H₂O/UCCGSD 的单点比较；202 行是重复已准备描述符的网络前向计时，不含描述符、VQE 或态/性质计算。保留工作流公式并单独计算标签开销（N₂ 19 个、LiH 8 个，不含仅作评测的测试标签）。|
