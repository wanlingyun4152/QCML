"""Precommitted label protocol. No target labels are used to construct the split."""
import copy
import random
from .common import ROOT, VERSION, now, read, write, sha, checked, safe_parent, own_hashes, check_backend
from pathlib import Path
import tempfile

BASES = [('sto-3g', 6, 44), ('6-31g*', 16, 434), ('cc-pvdz', 19, 629)]
ANCHOR_R = '1.5475'
SPLIT_SEED = 4204
THRESHOLDS = {
    'norm_error': 1e-8, 'abs_S2': 1e-6, 'fci_residual_Eh': 1e-6,
    'fci_energy_tol_Eh': 1e-10, 'fci_internal_residual_Eh': 1e-7,
    'rhf_energy_tol_Eh': 1e-11, 'gradient_inf': 1e-5,
    'min_variational_gap_Eh': -1e-7, 'max_label_gap_Eh': 5e-4,
    'seed_energy_spread_Eh': 1e-8, 'seed_parameter_rmse': 5e-4,
    'seed_min_overlap_squared': 1-1e-6, 'gauge_min_singular_value': 1e-6,
    'gauge_orthogonality_error': 1e-8,
}
OPTIMIZER = {'method': 'L-BFGS-B', 'maxiter': 300, 'ftol': 1e-12,
             'gtol': 1e-6, 'maxls': 40, 'maxcor': 20,
             'seeds': [0, 1, 2], 'init_scale': .001}

def geometry_grid():
    # Integer arithmetic prevents float-string inconsistencies across tasks/bases.
    out = [('%d.%02d' % (i//100, i%100)) for i in range(80, 281)]
    return sorted(out + [ANCHOR_R], key=float)

def nested_order(train):
    remaining = set(train)
    selected = []
    for r in [ANCHOR_R, min(train, key=float), max(train, key=float)]:
        if r in remaining:
            remaining.remove(r); selected.append(r)
    while remaining:
        r = min(remaining, key=lambda x: (-min(abs(float(x)-float(y)) for y in selected), float(x)))
        remaining.remove(r); selected.append(r)
    return selected

def split_protocol():
    grid = geometry_grid()
    forced = {'0.80', ANCHOR_R, '2.80'}
    shuffled = [r for r in grid if r not in forced]
    random.Random(SPLIT_SEED).shuffle(shuffled)
    val = set(shuffled[:30]); test = set(shuffled[30:60])
    train = set(grid)-val-test
    order = nested_order(train)
    return {'seed': SPLIT_SEED, 'geometry_unit': 'Angstrom',
            'grid': grid, 'counts': {'train': len(train), 'val': len(val), 'test': len(test)},
            'assignment': {r: ('val' if r in val else 'test' if r in test else 'train') for r in grid},
            'forced_training_geometries': sorted(forced, key=float),
            'nested_training_order': order,
            'nested_training_sets': {str(k): order[:k] for k in (8,16,32,64,128,142)},
            'same_geometries_split_together_across_all_bases': True,
            'external_or_OOD_test': False,
            'note': 'New interpolation split on a range previously studied; no fresh external-test claim. Source pretraining must use TRAIN ONLY.'}

def make_tasks():
    split = split_protocol()
    return [{'index': bidx*len(split['grid'])+i, 'basis_index': bidx, 'geometry_index': i,
             'basis': b, 'n_spatial': m, 'n_parameters': n,
             'R_key': r, 'R_angstrom': float(r), 'split': split['assignment'][r],
             'system': 'LiH', 'charge': 0, 'spin': 0, 'nalpha': 2, 'nbeta': 2,
             'family': 'uccsd', 'layers': 1, 'ncore': 0}
            for bidx,(b,m,n) in enumerate(BASES) for i,r in enumerate(split['grid'])]

def validate_reference(ref):
    ref = Path(ref).expanduser().resolve()
    lock = read(ROOT/'reference_lock.json')
    checked(ref/'plan.json', lock['plan_sha256'])
    for i,row in lock['tasks'].items():
        d = ref/'runs'/('task_%02d'%int(i))
        for name,h in row['files'].items():
            checked(d/name,h)
        s,r = read(d/'status.json'),read(d/'result.json')
        if s['status'] != 'COMPLETED_REFERENCE_ONLY' or not r['full_FCI']['numerical_checks_passed']:
            raise ValueError('Reference not accepted: '+str(d))
        if r['task'] != row['task']:
            raise ValueError('Reference task changed')
    return ref,lock

def prepare(backend,reference,out_parent):
    backend = check_backend(backend)
    reference,lock = validate_reference(reference)
    parent = safe_parent(out_parent,[ROOT,backend,reference])
    suite = Path(tempfile.mkdtemp(prefix='qcml_uccsd_scan_',dir=str(parent)))
    for name in ('logs','runs','anchors','parameter_maps'):
        (suite/name).mkdir()
    plan = {'version': VERSION, 'created_UTC': now(), 'backend_package': str(backend),
            'reference_suite': str(reference), 'reference_plan_sha256': lock['plan_sha256'],
            'code_sha256': own_hashes(), 'reference_locks': lock['tasks'],
            'tasks': make_tasks(), 'split': split_protocol(),
            'thresholds': copy.deepcopy(THRESHOLDS), 'optimizer': copy.deepcopy(OPTIMIZER),
            'orbital_gauge': 'fixed RHF-anchor polar alignment, separately in occupied/virtual + symmetry blocks; all orbitals retained',
            'anchor_R_angstrom': float(ANCHOR_R), 'anchor_reference_indices': [2,7,12],
            'labels_are_not_legacy_303_or_159_columns': True,
            'cross_geometry_warm_start': False, 'FCI_used_as_VQE_initial_state': False,
            'label_selection': 'seed0 only, only when all three fixed seeds satisfy the locked quality/stability protocol',
            'ML_training_performed': False, 'ML_final_test_evaluated': False,
            'scope': 'New full-space UCCSD label generation and raw transfer-ready dataset; no training, fine-tuning, energies predicted by ML, forces or MD'}
    write(suite/'plan.json',plan)
    write(suite/'transfer_protocol.json',{
        'source_basis':'sto-3g','target_bases':['6-31g*','cc-pvdz'],
        'training_geometries':plan['split']['counts']['train'],
        'validation_geometries':30,'test_geometries':30,
        'nested_training_sizes':[8,16,32,64,128,142],
        'comparison':'pretrained backbone + new basis-specific output head versus scratch on identical target subsets',
        'not_implemented_here':['ML input normalization','pretraining','fine-tuning','final model evaluation'],
        'legacy_checkpoint_is_not_loaded':True,
        'note':'Input schema and parameter coordinates change. Do not directly load legacy heads; source/target input adaptation must be explicit.'})
    print('suite_dir = '+str(suite))
    return suite
