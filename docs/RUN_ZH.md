# 如何在本地或超算运行

从解压后的 `QCML/` 根目录开始。下列路径中的 `/path/to/...` 需要换成你自己的文件。先激活环境，不调用旧的 `liujie` 环境或固定的登录节点解释器：

```bash
conda activate liujie_rebuild
export QCML_PYTHON="$(command -v python)"
export QCML_CODE="$PWD"
"$QCML_PYTHON" -B scripts/check_inputs.py
```

仅校验文件、读测试输入需要 NumPy；训练与推理另需 PyTorch；重算电子结构需 SciPy、PySCF，部分历史模块另有依赖。见各 `requirements.txt`。已训练的检查点按张量格式加载，网络严格匹配；几何输入已经归一化，不要重新拟合 scaler。

## 没有训练数据也可做什么？

直接打开 `test_inputs/<case>/geometries.csv` 查看逐点数据。`inputs.npz` 只有 `X`、`numeric_raw`、`index`、`R_angstrom`、`sample_id`、`task` 六个数组。分类与数值列按 `schema.json` 的顺序排列。原子数、门数、Pauli 项数和 HOMO/LUMO 等是输入描述符；`parameter_map.json` 是生成元顺序及固定算符系数，没有振幅标签。

如果已有相应的目标检查点：

```bash
"$QCML_PYTHON" -B scripts/predict.py --task n2 \
  --checkpoint /path/to/N2/seed0/best.pt --out ../N2_pred.npz
"$QCML_PYTHON" -B scripts/predict.py --task lih_631gstar \
  --checkpoint /path/to/LiH/seed0/best.pt --out ../LiH631_pred.npz
"$QCML_PYTHON" -B reporting/plot_amplitudes.py --task n2 \
  --pred ../N2_pred.npz --out ../N2_amplitude_by_R.pdf
"$QCML_PYTHON" -B scripts/benchmark_inference.py --task n2 \
  --checkpoint /path/to/N2/seed0/best.pt
```

`predict.py` 是仅用 X 的前向预测，不调用 VQE 优化。`plot_amplitudes.py` 在测试键长之间连线以辨认每一维；未在中间构型估算振幅。计时器与 SI 均为 CPU 单线程、10 次预热、默认 30 次计时，分别测 1 行、测试批、202 行。202 行取重复的已准备描述符，不能解释为从 202 个新构型计算完整 PES 的时间。

## 从原有数据重新微调

只有测试输入不能训练模型。下列两个文件是你自己已有的上游归档名，不是本包的子文件。`stage_training.py` 会核验整包 SHA-256、各目标数据和三个预训练源权重，然后把训练所需材料放到新目录。不会还原以前的训练结果，也不会修改原包。

```bash
"$QCML_PYTHON" -B scripts/stage_training.py --task n2 \
  --archive /path/to/QCML_N2_Finetuning_SampleSize.zip \
  --work-dir "$PWD/../qcml_retrain_N2"
"$QCML_PYTHON" -B scripts/stage_training.py --task lih_631gstar \
  --archive /path/to/QCML_LiH631_Finetuning_SampleSize.zip \
  --work-dir "$PWD/../qcml_retrain_LiH631"
```

N₂ 的十点用 `nested`（从端点开始最远点采样）。`run_one.py` 是精确指定点数的入口；原 `run_size.py` 的预设粗扫列表本身不包含十点。

```bash
qcml_n2="$QCML_CODE/../qcml_retrain_N2"
for qcml_seed in 0 1 2; do
  "$QCML_PYTHON" -B "$qcml_n2/run_one.py" --layout nested --n 10 \
    --seed "$qcml_seed" --out "$qcml_n2/runs"
done
```

LiH 的五点用 `grid`，三个验证构型不是 30 个测试构型。不要把 `--validation 3` 改成 30 来重现 Fig. S7。

```bash
qcml_lih="$QCML_CODE/../qcml_retrain_LiH631"
"$QCML_PYTHON" -B "$qcml_lih/run_study.py" --validation 3 --layout grid \
  --n 5 --workers 1 --out "$qcml_lih/runs"
"$QCML_PYTHON" -B "$qcml_lih/physics.py" score --out "$qcml_lih/runs" --workers 1
```

N₂ 在每个 seed 的 `test_metrics.json` / `test_results.tsv` 输出 VQE 比较；LiH 的 `physics.csv` 取 `QCML_minus_VQE_mHa` 和 `fidelity_to_VQE`。原物理评分器也提供同基组 FCI 诊断列，最终主图不读这两列。两项均不使用测试集挑选 epoch；十点/五点是对既定测试集的样本数研究中选出的展示点数。具体的训练、验证和测试键长在各 `selected_geometry.json`。发布包通过校验的两个 seed-0 前向输出与已核对的重跑输出逐元素相同。

## 17 任务核心模型与 GNN

原始模型复用 17 张历史有标签文本表，设置 `QCML_DATA_DIR` 指向 `QCML_Legacy_Exact_Recovery/raw`。在**空的运行目录**运行 `models/main17/nn.py`（它会检查当前目录有无同名旧检查点）；其学习率调度器包含旧版 PyTorch 的 `verbose` 参数。保留原脚本以对应历史实验，使用兼容的历史 PyTorch 或在自己的工作副本去掉该展示参数。已有原始检查点时可用 `scripts/main_predict.py --checkpoint /path/to/transformer_model_params.pth --out ../main17_predictions.npz` 对每个构型单独推理。

后来的 17 任务架构比较使用另一个分组模型，训练和汇总命令如下。`QCML_PREPARED` 指向包括 `manifest.json`、`schema.json`、`samples.tsv` 和各分区训练数组的已校验目录，**不是**本包的 `test_inputs/joint17`。

```bash
export QCML_PREPARED=/path/to/QCML_Legacy_Exact_Recovery/prepared
export QCML_OUT=/path/to/a/new/joint17_run
"$QCML_PYTHON" -B models/joint17/qcml.py preflight --prepared "$QCML_PREPARED"
sbatch cluster/joint17.slurm
# 六个作业均完成以后：
"$QCML_PYTHON" -B models/joint17/qcml.py collect --root "$QCML_OUT"
```

Slurm 数组 0–2 为 GNN、3–5 为 Transformer，不设并发上限；请求独占，是否同时启动取决于调度资源。没有 Slurm 时也能单独运行：

```bash
"$QCML_PYTHON" -B models/joint17/qcml.py train --prepared "$QCML_PREPARED" \
  --model transformer --seed 0 --epochs 3000 --threads 1 --out "$QCML_OUT/transformer/seed0"
"$QCML_PYTHON" -B scripts/core_predict.py --model transformer \
  --checkpoint "$QCML_OUT/transformer/seed0/best.pt" --out ../joint17_predictions.npz
```

GNN 用 `--model gnn` 及其自身权重；`graph_features` 根据测试输入实际的分子和 R 生成原子序数及 Å 距离。两个核心模型均有 303 个共享输出，用 `test_inputs/joint17/valid_coordinates.json` 的零基索引选择各任务的有效坐标。Table S4 请用 `collect` 在验证集上的各 seed 汇总，不能从无标签测试预测反推。

独立加权损失对照示例：`models/loss17/qcml.py train --prepared "$QCML_PREPARED" --config models/loss17/configs/transformer.json --loss weighted --seed 0 --epochs 3000 --purpose formal --out /path/to/new/run`（用 Python 执行）。分别运行 weighted / unweighted、三个种子。`reporting/plot_core_loss.py --help` 给出从六份 history.tsv 绘制两个验证指标的选项。

## 物理参照、较大训练集对照、动力学与绘图

- N₂ VQE：`chemistry/n2_reference/reference/n2_benchmark.py` 的命令为 `references`、`gradient-check`、`vqe`、`collect`。显式传 `--config "$QCML_CODE/chemistry/n2_reference/configs/uccsd_dense.json" --root /path/to/new/reference_run`；单点优化还需 `--index` 和 `--seed`。参照计算内部的 CASCI 用作独立电子结构校验，不改变 Fig. S6/S8 的 VQE 比较基准。
- LiH 6-31G*：`chemistry/lih_multistart/scan/scan_stage4.py --help`、`polish/polish.py` 和 `regauge/regauge.py` 实现多初值、收敛细化及轨道/振幅坐标对齐。原生产驱动核验上游电子积分、源码、参照目录和摘要；不能仅凭公开测试描述符重建。`core_fci/reference_solver/` 是原六分子同基组参照的不同流程。
- 35/16 点初始化对照：`controls/initialization/controlled_comparison.py` 和外部 `QCML_FCI_VQE_Control_Results_20261127.zip` 的 `finetune/plan.json`、`finetune/input_snapshot/` 等配合。已有完整旧归档时，在该归档解压目录下运行 `python -B reproduce.py reproduce --out /path/to/new/control_run`。这里的 35/16 对照不替代最终少点主图。
- 动力学：`dynamics/lih_nve/run_nve.py run --parent /path/to/verified_parent_suite --out-parent /path/to/new_runs --python "$QCML_PYTHON"`（用 Python 执行）。需要**历史 PES 模型检查点**、17 张历史输入表、轨道与父算例校验材料；父算例确切文件名及哈希在 `parent_lock.json`。要单独跑利用合成输入的回归测试，可在 `dynamics/lih_nve` 执行 `QCML_BASE="$PWD" python -B -m unittest discover -s tests`。S9 只读最终轨迹。
- SI Figs. S6–S8：已有最终制图归档 `QCML_FewPoint_Source_and_Data.zip` 时，将其中 `SI_data/` 放到单独制图工作目录，复制 `reporting/fewpoint/code/` 到同一级，如下运行。不要以旧版 SI 包的 35/16 数据替换该目录。Fig. S9 输入是最终 3201 帧的 `LiH_NVE_trajectory.tsv`。

```bash
# 在含 code/ 与 SI_data/ 的独立制图目录中：
"$QCML_PYTHON" -B code/draw_S6_S8.py --figures S6 S7 S8
# S9 可从任意目录运行：
"$QCML_PYTHON" -B "$QCML_CODE/reporting/plot_S9.py" \
  --trajectory /path/to/LiH_NVE_trajectory.tsv --out /path/to/figures
```

初始条件不含轨迹；公开包不会携带计算结果。需要在集群保留可运行环境时，优先保留经过校验的外部归档和你自己的 checkpoint；不要用未经校验的同名文件替换。

### 少点实验的参考环境

原两份少点实验归档记录 Python 3.12.14、NumPy 2.3.5、SciPy 1.17.0、PyTorch 2.15.0+cpu、PySCF 2.15.1，拟合时为 CPU 单线程；制图为 Matplotlib 3.10.8。该组合是这两组计算的记录，不是原始历史代码所有模块的统一版本要求。按原生模块的 requirements 安装。
