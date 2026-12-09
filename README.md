# QCML: source code and test-set inputs

Companion to *Quantum-centric machine learning for molecular dynamics*. This distribution contains the source, run configurations, test descriptors and run instructions. See [论文与 SI 的代码对照（中文）](docs/MANUSCRIPT_MAP_ZH.md) and [复现说明（中文）](docs/RUN_ZH.md).

| Experiment | Native source | Public inference inputs |
|---|---|---|
| Historical joint model for the six-molecule PES, H₂O angle transfer, H₆ and dynamics | `models/main17/`, `chemistry/historical_vqe/` | `test_inputs/main17/`: 798 × 14, original row split |
| 17-task joint Transformer and SchNet-inspired GNN | `models/joint17/` | `test_inputs/joint17/`: 605 × 14; GNN also reconstructs atomic numbers and distances |
| Independent 17-task weighted/unweighted loss experiment | `models/loss17/` | Same geometry-partition design; validation histories are run outputs |
| N₂ / UCCSD transfer, 10 train + 9 validation, 9 test | `transfer/n2/` | `test_inputs/n2/`: 9 × 16; 135 amplitudes |
| LiH / UCCSD / 6-31G* transfer, 5 train + 3 validation, 30 test | `transfer/lih_631gstar/` | `test_inputs/lih_631gstar/`: 30 × 14; 434 amplitudes |
| Larger-set initialization controls (35 N₂ or 16 LiH training geometries) | `controls/initialization/` | Same test geometries; a separate experiment |
| Long LiH NVE trajectory | `dynamics/lih_nve/` | `test_inputs/dynamics/lih_initial_conditions.json` |

Start here (from the directory containing this README):

```bash
python -B scripts/check_inputs.py
```

This needs only NumPy. With your trained target weights, no test labels are needed for inference:

```bash
python -B scripts/predict.py --task n2 --checkpoint /path/to/n2/seed0/best.pt --out ../N2_predictions.npz
```

The output amplitudes can be passed to the corresponding scientific backend to evaluate the state. The target PES panels in SI Figs. S6–S8 use optimized UCCSD-VQE at matching geometries as the reference. Earlier 35/16-geometry controls and the original main-text model must not be substituted for these fits.

`test_inputs/` contains molecular/circuit descriptors (including frontier-orbital energies), IDs, test bond lengths, task metadata and excitation-coordinate maps. Targets, VQE/FCI energy tables, wavefunctions, optimized/predicted amplitudes, trajectories, trained checkpoints, and generated plots/logs are not distributed. Private scientific inputs and checkpoints must be supplied separately to retrain or regenerate a numerical figure. Fixed constants, thresholds and hashes in historical source files are part of the computation and its integrity checks.

[Run instructions](docs/RUN_ZH.md) identify the exact external archive names and working layouts. [Coverage and limitations](docs/MANUSCRIPT_MAP_ZH.md) distinguish historical source, modern controls and experiments without an archived standalone driver. `UPSTREAM_FILES.tsv` records source file lineage; `docs/SOURCE_ARCHIVES.json` records upstream hashes; `SHA256SUMS` covers this release. User-facing CLI wrappers are supplied in `scripts/`, plots in `reporting/` and an optional Slurm array in `cluster/`.
