#!/usr/bin/env python3
"""Read existing stage4 labels; produce a new, gauge-covariant coordinate release.
No SCF/FCI solve, no VQE optimization, no ML fitting or test scoring.
"""
import argparse
import csv
import datetime as dt
import hashlib
import importlib
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import tarfile
import tempfile
import time
import traceback
import numpy as np
from coordinate import UCCSDTransport, block_polar, rotate_ci, require

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
ARCHIVE_CAP = 12 * 1024**2
CONTENT_CAP = 20 * 1024**2
POLICY = {
    'version': 'stage4_two_chart_regauge_v1_1_pullback',
    'previous_policy_version': 'stage4_two_chart_regauge_v1',
    'stationarity_certificate_chart': 'original_stage4_parameter_coordinates',
    'new_chart_gradient_inf_is_diagnostic_only': True,
    'replaces_v1_extra_new_chart_gradient_gate': True,
    'gradient_l2_preservation_tolerance': 1e-8,
    'basis': 'cc-pvdz', 'n_spatial': 19, 'n_parameters': 629,
    'old_chart_for_R_le': 2.49, 'new_chart_anchor_R_angstrom': 2.49,
    'anchor_index': 574, 'anchor_split': 'train',
    'new_chart_for_R_gt': 2.49, 'affected_indices': list(range(575, 606)),
    'no_geometry_deleted': True, 'no_repartitioning': True,
    'new_reference_is_saved_RHF_subspaces_not_VQE_or_FCI_state': True,
    'correction_applies_to_all_splits_by_geometry_not_by_errors': True,
    'state_abs_tolerance': 1e-8, 'energy_abs_tolerance_Eh': 1e-9,
    'FCI_residual_tolerance_Eh': 1e-6, 'norm_tolerance': 1e-8,
    'S2_tolerance': 1e-6, 'gradient_inf_limit': 1e-5,
    'parameter_roundtrip_tolerance': 1e-9, 'generator_coefficient_tolerance': 1e-10,
    'gradient_covariance_tolerance': 1e-8, 'min_chart_singular_value': 1e-6,
    'no_global_smoothness_or_derivative_continuity_guarantee': True,
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def read(path):
    p = Path(path)
    require(p.stat().st_size <= 4*1024**2, 'Oversize JSON: '+str(p))
    return json.loads(p.read_text(encoding='utf-8'))


def write(path, obj):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name+'.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    tmp.replace(p)


def table(path, rows):
    if not rows:
        return
    with Path(path).open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t'); w.writeheader(); w.writerows(rows)


def safe_parent(path, protected):
    p = Path(path).expanduser().resolve()
    for root in protected:
        r = Path(root).expanduser().resolve()
        require(not (p == r or r in p.parents), 'Output inside protected tree: '+str(r))
    p.mkdir(parents=True, exist_ok=True)
    return p


def child(root, rel):
    r = Path(root).resolve(); p = (r/rel).resolve()
    require(p != r and r in p.parents, 'Source path outside declared root: '+str(rel))
    return p


def checked(p, expected, inputs):
    p = Path(p).resolve()
    require(p.is_file(), 'Missing file: '+str(p))
    got = sha(p); require(got == expected, 'Hash mismatch: '+str(p))
    inputs[str(p)] = got
    return p


def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: np.array(z[k], copy=True) for k in z.files}


def mapping_from_ops(ops, labels):
    return [{'parameter_index': j, 'layer': 0, 'base_index': j, 'label': labels[j],
             'terms': [{'word': [list(x) for x in w], 'coefficient': c} for w, c in sorted(op.terms.items())]}
            for j, op in enumerate(ops)]


def check_mapping(a, b):
    require(len(a) == len(b), 'Parameter count changed')
    for x, y in zip(a, b):
        require(x['parameter_index'] == y['parameter_index'] and x['label'] == y['label']
                and x['layer'] == y['layer'], 'Operator label/order changed')
        def terms(t):
            return {tuple(tuple(v) for v in z['word']): float(z['coefficient']) for z in t['terms']}
        xx, yy = terms(x), terms(y)
        require(xx.keys() == yy.keys(), 'Operator terms changed')
        require(max(abs(xx[k]-yy[k]) for k in xx) < 1e-14, 'Operator normalization changed')


def energy_residual(h, state):
    v = np.asarray(state).reshape(-1); norm = float(v@v); require(norm > 0, 'Zero state')
    hv = h.apply(v); e = float(v@hv/norm)
    return e, float(np.linalg.norm(hv-e*v)/np.sqrt(norm))


def gradient_certificate(old_gradient, new_gradient, q, codec, meta, policy=POLICY):
    """Preserve the ORIGINAL coordinate-specific stationarity certificate.

    theta_new = M theta_old. The full, normalized pool is checked to have
    B.T B = 0.5 I, and occupied/virtual orthogonal rotations preserve the
    coefficient subspace. Thus M is orthogonal in this implementation:
    g_new = M g_old; g_old = M.T g_new. For a non-isotropic parameter metric
    these rotate calls are NOT the gradient rule and are explicitly refused.

    A maximum gradient COMPONENT need not stay below the same number after
    a coordinate rotation. We report the new-chart limit but do not present
    it as a coordinate-independent invariant or claim a new optimization.
    """
    require(codec.gram_half_identity_error < 1e-12,
            'Non-isotropic parameter metric: cannot use orthogonal gradient transport')
    old = np.asarray(old_gradient, dtype=float)
    new = np.asarray(new_gradient, dtype=float)
    require(old.shape == new.shape == (codec.nparams,), 'Bad gradient dimensions')
    require(np.isfinite(old).all() and np.isfinite(new).all(), 'Nonfinite gradient')
    recorded = float(meta['gradient_inf'])
    require(np.isfinite(recorded) and recorded >= 0, 'Invalid recorded source gradient')
    forward, err_f = codec.rotate(old, q)
    pullback, err_b = codec.rotate(new, np.asarray(q).T)
    limit = policy['gradient_inf_limit']
    old_inf = float(np.max(np.abs(old)))
    new_inf = float(np.max(np.abs(new)))
    pull_inf = float(np.max(np.abs(pullback)))
    old_l2 = float(np.linalg.norm(old))
    new_l2 = float(np.linalg.norm(new))
    values = {
        'old_gradient_inf': old_inf,
        'recorded_old_gradient_inf': recorded,
        'old_gradient_inf_replay_abs': abs(old_inf-recorded),
        'new_gradient_inf': new_inf,
        'new_gradient_inf_below_1e5_diagnostic': new_inf < limit,
        'gradient_pulled_back_inf': pull_inf,
        'gradient_covariance_max_abs': float(np.max(np.abs(new-forward))),
        'gradient_pullback_max_abs': float(np.max(np.abs(pullback-old))),
        'old_gradient_l2': old_l2, 'new_gradient_l2': new_l2,
        'gradient_l2_change_abs': abs(new_l2-old_l2),
        'gradient_forward_projection_error': err_f,
        'gradient_pullback_projection_error': err_b,
        'stationarity_certificate_chart': policy['stationarity_certificate_chart'],
        'new_optimization_convergence_claim': False,
    }
    checks = {
        'gradient_covariance': values['gradient_covariance_max_abs'] < policy['gradient_covariance_tolerance'],
        'gradient_pullback': values['gradient_pullback_max_abs'] < policy['gradient_covariance_tolerance'],
        'old_gradient_replay': values['old_gradient_inf_replay_abs'] < 1e-8,
        'source_record_gradient_lt_1e5': recorded < limit,
        'source_recomputed_gradient_lt_1e5': old_inf < limit,
        'pulled_back_gradient_lt_1e5': pull_inf < limit,
        'gradient_l2_preserved': values['gradient_l2_change_abs'] < policy['gradient_l2_preservation_tolerance'],
        'gradient_forward_projection': err_f < policy['generator_coefficient_tolerance'],
        'gradient_pullback_projection': err_b < policy['generator_coefficient_tolerance'],
    }
    return values, checks


def physical_check(theta, ci, reference_ci, old_theta, old_ci, old_reference_ci,
                   q, codec, old_ansatz, new_ansatz, old_h, new_h, meta, policy=POLICY):
    """Real state/gradient checks; no optimizer is called here."""
    old_e, old_g = old_ansatz.value_grad(old_theta)
    new_e, new_g = new_ansatz.value_grad(theta)
    state = new_ansatz.state(theta)
    old_state = old_ansatz.state(old_theta)
    expected = np.asarray(ci).reshape(-1)
    old_source = np.asarray(old_ci).reshape(-1)
    fci = np.asarray(reference_ci).reshape(-1)
    ef, residual = energy_residual(new_h, fci)
    ef0, residual0 = energy_residual(old_h, old_reference_ci)
    gradient_values, gradient_checks = gradient_certificate(old_g, new_g, q, codec, meta, policy)
    fid = float((state@fci)**2 / ((state@state)*(fci@fci)))
    new_s2 = new_h.spin_square(state)
    vals = {
        'old_state_replay_max_abs': float(np.max(abs(old_state-old_source))),
        'new_state_vs_rotated_old_max_abs': float(np.max(abs(state-expected))),
        'old_energy_replay_abs_Eh': abs(old_e-meta['E_total_Eh']),
        'energy_coordinate_change_Eh': new_e-old_e,
        'old_gradient_inf_replay_abs': abs(float(abs(old_g).max())-meta['gradient_inf']),
        'new_gradient_inf': float(abs(new_g).max()),
        'new_E_total_Eh': float(new_e), 'new_E_FCI_Eh': float(ef),
        'new_delta_Eh': float(new_e-ef), 'FCI_energy_coordinate_change_Eh': float(ef-ef0),
        'old_FCI_residual_Eh': residual0, 'new_FCI_residual_Eh': residual,
        'new_norm2': float(state@state), 'new_FCI_norm2': float(fci@fci),
        'new_S2': float(new_s2), 'new_fidelity_to_FCI': fid,
        'fidelity_coordinate_change': fid-meta['fidelity_to_full_FCI'],
        'optimizer_called': False, 'original_optimizer_success': meta['optimizer_success'],
    }
    vals.update(gradient_values)
    require(all(np.isfinite(v) for v in vals.values() if isinstance(v, (float, np.floating))), 'Nonfinite check')
    checks = {
        'old_state_replay': vals['old_state_replay_max_abs'] < policy['state_abs_tolerance'],
        'same_state_in_new_coordinates': vals['new_state_vs_rotated_old_max_abs'] < policy['state_abs_tolerance'],
        'old_energy_replay': vals['old_energy_replay_abs_Eh'] < policy['energy_abs_tolerance_Eh'],
        'same_energy': abs(vals['energy_coordinate_change_Eh']) < policy['energy_abs_tolerance_Eh'],
        'gradient_covariance': vals['gradient_covariance_max_abs'] < policy['gradient_covariance_tolerance'],
        'old_gradient_replay': vals['old_gradient_inf_replay_abs'] < 1e-8,
        'FCI_energy': abs(vals['FCI_energy_coordinate_change_Eh']) < policy['energy_abs_tolerance_Eh'],
        'FCI_residual': residual < policy['FCI_residual_tolerance_Eh'],
        'norm': abs(vals['new_norm2']-1) < policy['norm_tolerance'],
        'FCI_norm': abs(vals['new_FCI_norm2']-1) < policy['norm_tolerance'],
        'S2': abs(new_s2) < policy['S2_tolerance'],
        'fidelity_preserved': abs(vals['fidelity_coordinate_change']) < 1e-8,
        'old_optimizer_success': meta['optimizer_success'] is True,
        'label_energy_quality_unchanged': -1e-7 <= vals['new_delta_Eh'] <= .0005,
    }
    checks.update(gradient_checks)
    vals['diagnostics_not_release_gates'] = {
        'new_chart_gradient_inf_lt_1e5': vals['new_gradient_inf_below_1e5_diagnostic']}
    vals['checks'] = checks; vals['passed'] = all(checks.values())
    return vals, state


def training_continuity(folder):
    rows = []
    for bi, basis in enumerate(('sto-3g', '6-31g*', 'cc-pvdz')):
        z = load_npz(Path(folder)/('basis_%d'%bi)/'train.npz')
        for j in range(1, len(z['theta'])):
            dr = float(z['R_angstrom'][j]-z['R_angstrom'][j-1]); require(dr > 0, 'Unsorted training R')
            delta = z['theta'][j]-z['theta'][j-1]; rmse = float(np.sqrt(np.mean(delta**2)))
            rows.append({'basis': basis, 'R_left': float(z['R_angstrom'][j-1]), 'R_right': float(z['R_angstrom'][j]),
                         'delta_R': dr, 'parameter_RMSE_step': rmse, 'parameter_max_abs_step': float(abs(delta).max()),
                         'parameter_RMSE_per_Angstrom': rmse/dr,
                         'note': 'training only; description, not a global continuity certificate'})
    return rows


def release_dataset(src, out, source_manifest, transformations, policy=POLICY):
    """Mechanical coordinate conversion applies equally to train/val/test.
    No validation/test performance or continuity statistic is computed.
    """
    src, out = Path(src), Path(out)
    require(set(transformations) == set(policy['affected_indices']), 'Incomplete coordinate conversion')
    final = out/'release'/'dataset_stage4'; require(not final.exists(), 'Refuse overwrite')
    final.parent.mkdir(exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix='.regauge_dataset_', dir=str(final.parent)))
    files = {}; changed_rows = []; unchanged = 0
    try:
        for rel, h in source_manifest['files'].items():
            p = child(src, rel); require(sha(p) == h, 'Source data hash mismatch')
            target = tmp/rel; target.parent.mkdir(parents=True, exist_ok=True)
            if rel.startswith('basis_2/') and rel.endswith('.npz'):
                # Uses target arrays solely to apply the frozen orbital coordinate map.
                z = load_npz(p)
                idx_file = p.with_name(p.stem+'_index.tsv')
                with idx_file.open() as f: indexes = list(csv.DictReader(f, delimiter='\t'))
                require(len(indexes) == len(z['theta']), 'Index/data count mismatch')
                new_theta = z['theta'].copy()
                for j, row in enumerate(indexes):
                    idx = int(row['point_index'])
                    if idx in transformations:
                        tr = transformations[idx]
                        old = np.load(tr['source_label_file'], allow_pickle=False)
                        require(np.array_equal(z['theta'][j], old), 'Release row differs from checked seed0 label')
                        require(float(row['R_angstrom']) == float(z['R_angstrom'][j]) and
                                row['sample_id'] == str(z['sample_id'][j]), 'Sample identities disagree')
                        new_theta[j] = tr['new_theta']
                        changed_rows.append({'point_index': idx, 'split': p.stem, 'R_angstrom': float(z['R_angstrom'][j]),
                            'sample_id': str(z['sample_id'][j]), 'old_label_sha256': tr['old_label_sha256'],
                            'new_label_sha256': tr['new_label_sha256'], 'conversion_file': tr['conversion_file'],
                            'rule_uses_model_error': False})
                    else:
                        unchanged += 1
                zp = dict(z); zp['theta'] = new_theta
                np.savez_compressed(target, **zp)
                reload = load_npz(target)
                require(all(np.array_equal(z[k], reload[k]) for k in z if k != 'theta'), 'Feature/id metadata changed')
            elif rel.startswith('basis_2/') and rel.endswith('_index.tsv'):
                with p.open() as f: rows = list(csv.DictReader(f, delimiter='\t'))
                for row in rows:
                    idx = int(row['point_index'])
                    if idx in transformations:
                        row['raw_point_directory'] = transformations[idx]['output_point_dir']
                        row['label_sha256'] = transformations[idx]['new_label_sha256']
                table(target, rows)
            elif rel == 'training_parameter_continuity.tsv':
                continue
            else:
                shutil.copyfile(p, target)
            files[rel] = sha(target)
        require(len(changed_rows) == len(transformations), 'Not all conversions used exactly once')
        train_rows = training_continuity(tmp)
        table(tmp/'training_parameter_continuity.tsv', train_rows)
        files['training_parameter_continuity.tsv'] = sha(tmp/'training_parameter_continuity.tsv')
        table(tmp/'coordinate_changes.tsv', changed_rows); files['coordinate_changes.tsv'] = sha(tmp/'coordinate_changes.tsv')
        # Original source evidence retained as parent lineage, not mislabelled new theta hashes.
        new = dict(source_manifest)
        new.update(status='READY_FOR_GAUGE_REVIEW', created_UTC=dt.datetime.now(dt.timezone.utc).isoformat(),
                   files=files, coordinate_protocol=policy, coordinate_representation_changed=True,
                   source_dataset=str(src.resolve()), source_dataset_manifest_sha256=sha(src/'manifest.json'),
                   parent_source_results=source_manifest['source_results'], source_results={},
                   coordinate_changes=changed_rows, parent_labels_not_overwritten=True,
                   coordinate_asset_root=str(out.resolve()),
                   same_geometry_frame_rule='cc-pVDZ R<=2.49: original stage4. R>2.49: RHF block polar to saved 2.49 aligned RHF anchor. No neighboring label needed.',
                   SCF_performed=False, FCI_solved=False, VQE_optimized=False,
                   ML_training_performed=False, ML_final_test_evaluated=False,
                   test_labels_mechanically_reexpressed=True,
                   optimization_statuses_inherited_not_new_convergence_claim=True,
                   stationarity_certificate_chart=policy['stationarity_certificate_chart'],
                   new_chart_gradient_inf_threshold_not_required=True,
                   coordinate_validation_policy_changed_from_v1=True,
                   no_global_parameter_smoothness_or_uniqueness_claim=True,
                   required_next_step='Review training-only continuity and exact state/energy checks before fitting any ML model. Use new coordinates in physics evaluation.')
        for key, entry in source_manifest['source_results'].items():
            e = dict(entry)
            if int(key) in transformations:
                e = {'parent_result_sha256': e['result_sha256'], 'parent_label_sha256': e['label_sha256'],
                     'coordinate_conversion_json_sha256': transformations[int(key)]['conversion_sha256'],
                     'label_sha256': transformations[int(key)]['new_label_sha256']}
            new['source_results'][key] = e
        write(tmp/'manifest.json', new)
        require(not final.exists(), 'Concurrent dataset output detected'); tmp.rename(final)
        return final, changed_rows, train_rows
    except Exception:
        write(tmp/'INVALID_DO_NOT_TRAIN.json', {'status': 'FAILED_EXPORT'})
        raise


def publish(out):
    out = Path(out); dest = out.parent/(out.name+'_audit.tar.gz'); partial = Path(str(dest)+'.partial')
    require(not dest.exists() and not partial.exists(), 'Refuse archive overwrite')
    candidates = []
    for p in sorted(out.rglob('*')):
        if not p.is_file() or p.is_symlink() or p.suffix not in ('.json', '.tsv', '.txt', '.md', '.py'):
            continue
        require(p.stat().st_size <= 2*1024**2, 'Oversize text output')
        candidates.append(p)
    require(sum(p.stat().st_size for p in candidates) <= CONTENT_CAP, 'Audit content cap exceeded')
    with tarfile.open(partial, 'w:gz') as tf:
        for p in candidates:
            tf.add(p, arcname=out.name+'/'+str(p.relative_to(out)), recursive=False)
    if partial.stat().st_size > ARCHIVE_CAP:
        partial.unlink(); raise RuntimeError('Audit exceeds 12MiB; no archive published')
    partial.rename(dest); return dest


def run(a):
    lock = read(ROOT/'source_lock.json'); inputs = {}
    scan = Path(a.scan_suite).expanduser().resolve(); dataset = Path(a.dataset).expanduser().resolve()
    backend = Path(a.sector_package).expanduser().resolve(); scan_code = Path(a.scan_package).expanduser().resolve()
    checked(scan/'plan.json', lock['scan_plan_sha256'], inputs)
    checked(dataset/'manifest.json', lock['source_dataset_manifest_sha256'], inputs)
    plan = read(scan/'plan.json'); manifest = read(dataset/'manifest.json')
    for rel, h in lock['backend_files'].items(): checked(child(backend, rel), h, inputs)
    for rel, h in lock['scan_code_sha256'].items(): checked(child(scan_code, rel), h, inputs)
    for rel, h in lock['original_files'].items(): checked(child(scan, rel), h, inputs)
    for rel, h in manifest['files'].items(): checked(child(dataset, rel), h, inputs)
    for rel in ('coordinate.py', 'regauge.py', 'source_lock.json'):
        p = ROOT/rel; inputs[str(p)] = sha(p)
    require(manifest['plan_sha256'] == lock['scan_plan_sha256'], 'Dataset/scan plan mismatch')
    require(manifest['status'] == 'READY_FOR_LABEL_REVIEW' and len(manifest['source_results']) == 606, 'Incomplete source release')
    tasks = {int(t['index']): t for t in plan['tasks']}
    atask = tasks[POLICY['anchor_index']]
    require(atask['split'] == 'train' and atask['R_angstrom'] == 2.49 and atask['basis'] == 'cc-pvdz', 'Invalid training anchor')
    expected = sorted(t['index'] for t in tasks.values() if t['basis'] == 'cc-pvdz' and t['R_angstrom'] > 2.49)
    require(expected == POLICY['affected_indices'] == lock['indices'], 'Changed geometry range')
    parent = safe_parent(a.out_parent, [scan, dataset, backend, scan_code, ROOT])
    out = Path(tempfile.mkdtemp(prefix='qcml_regauge_', dir=str(parent)))
    print('regauge_suite = '+str(out), flush=True)
    report = {'status': 'RUNNING', 'source_dataset': str(dataset), 'source_suite': str(scan), 'policy': POLICY,
              'SCF_solved': False, 'FCI_solved': False, 'VQE_optimized': False, 'ML_trained': False,
              'ML_final_test_evaluated': False, 'test_label_coordinate_conversion_only': True,
              'python': sys.version, 'hostname': platform.node(), 'seconds': None}
    write(out/'status.json', report); write(out/'policy.json', POLICY); write(out/'input_hashes.json', inputs)
    t0 = time.perf_counter(); rc = 1; final = None
    try:
        sys.path[:0] = [str(backend), str(scan_code)]
        from qsector.algebra import pool
        from qsector.sector import Sector, CompiledPool, PySCFHamiltonian
        from qsector.ansatz import Ansatz
        from scan4.orbitals import rotate_integrals
        from pyscf import gto, lib, fci
        from pyscf.fci import addons
        lib.num_threads(a.threads)
        report['environment'] = {n: str(importlib.import_module(n).__version__) for n in ('numpy','scipy','pyscf')}
        for mod, root in [('qsector.algebra', backend), ('scan4.orbitals', scan_code)]:
            require(root in Path(importlib.import_module(mod).__file__).resolve().parents, 'Imported wrong module')
        def mol(R):
            return gto.M(atom=[('Li',(0,0,0)),('H',(0,0,float(R)))], basis='cc-pvdz', unit='Angstrom',
                         charge=0, spin=0, symmetry=True, cart=False, verbose=0)
        adir = scan/'runs'/('point_%04d'%atask['index'])
        az = load_npz(adir/'reference_gauge.npz'); ag = read(adir/'gauge.json')
        ca = az['mo_coeff_aligned']; symmetries = ag['orbital_symmetries']
        keys = [('occupied' if i < 2 else 'virtual', s) for i, s in enumerate(symmetries)]
        amol = mol(2.49)
        anchor_frame = out/'anchor'; anchor_frame.mkdir()
        np.savez_compressed(anchor_frame/'frame.npz', mo_coeff=ca, overlap_ao=az['overlap_ao'], R_angstrom=2.49)
        write(anchor_frame/'frame.json', {'source_point_index':574, 'R_angstrom':2.49, 'split':'train',
                'orbital_symmetries':symmetries, 'file_sha256':sha(anchor_frame/'frame.npz'),
                'kind':'saved_aligned_RHF_MOs; no optimized-theta choice'})
        q0, _ = block_polar(ca.T @ amol.intor('int1e_ovlp') @ ca, keys)
        require(np.max(abs(q0-np.eye(19))) < 1e-9, 'Charts do not join at anchor')
        mp = read(scan/'parameter_maps/m19.json'); ops, labels = pool(19, 2, 'uccsd')
        check_mapping(mp, mapping_from_ops(ops, labels))
        codec = UCCSDTransport(mp,19); require(codec.gram_half_identity_error < 1e-12, 'Metric not isotropic; gradient transport requires adjustment')
        sec = Sector(19); compiled = CompiledPool(sec, ops)
        reports = []; conversions = {}
        # Frozen training smoke points first; a failure prevents even mechanical test conversion.
        order = [576,577,579] + [i for i in expected if i not in (576,577,579)]
        for idx in order:
            task = tasks[idx]; report['stage'] = 'point_%04d'%idx; write(out/'status.json', report)
            d = scan/'runs'/('point_%04d'%idx); r = read(d/'result.json'); g = read(d/'gauge.json')
            z = load_npz(d/'reference_gauge.npz')
            require(r['quality']['passed'] and all(x['quality_passed'] for x in r['seeds']), 'Source point unqualified')
            require(r['task'] == task and g['orbital_symmetries'] == symmetries, 'Changed task/irrep layout')
            cmol = mol(task['R_angstrom']); c = z['mo_coeff_aligned']; s = cmol.intor('int1e_ovlp')
            require(np.max(abs(s-z['overlap_ao'])) < 1e-10, 'AO overlap rebuild mismatch')
            m = ca.T @ gto.intor_cross('int1e_ovlp', amol, cmol) @ c
            q, blocks = block_polar(m, keys, POLICY['min_chart_singular_value'])
            cnew = c @ q; hnew, enew = rotate_integrals(z['h1_mo'],z['eri_chemist'],q)
            orth = float(np.max(abs(cnew.T@s@cnew-np.eye(19))))
            density = float(np.max(abs(cnew[:,:2]@cnew[:,:2].T-c[:,:2]@c[:,:2].T)))
            require(orth < 1e-8 and density < 1e-8, 'RHF occupied projector/orthogonality changed')
            oldh = PySCFHamiltonian(sec,z['h1_mo'],z['eri_chemist'],z['enuc'])
            newh = PySCFHamiltonian(sec,hnew,enew,z['enuc'])
            oldans, newans = Ansatz(compiled,oldh), Ansatz(compiled,newh)
            oldf = z['full_ci_aligned'].reshape(sec.shape); newf = rotate_ci(oldf,q)
            independent = addons.transform_ci_for_orbital_rotation(oldf,19,(2,2),q)
            errf = float(np.max(abs(newf-independent))); require(errf < 1e-9, 'Independent CI transform mismatch')
            od = out/'conversions'/('point_%04d'%idx); od.mkdir(parents=True)
            seeds = []; new_vectors = []; new_states = []
            for k, meta in enumerate(r['seeds']):
                require(meta['seed'] == k, 'Seed order mismatch')
                original = load_npz(d/('seed%d'%k)/'optimized.npz')
                theta = original['theta']; oldci = original['state_ci'].reshape(sec.shape)
                nt, coefferr = codec.rotate(theta,q); back,_ = codec.rotate(nt,q.T)
                roundtrip = float(np.max(abs(back-theta)))
                require(roundtrip < POLICY['parameter_roundtrip_tolerance'], 'Parameter roundtrip failed')
                rotated = rotate_ci(oldci,q)
                check, rebuilt = physical_check(nt,rotated,newf,theta,oldci,oldf,q,codec,oldans,newans,oldh,newh,meta)
                check.update(seed=k, generator_projection_error=coefferr, parameter_roundtrip_error=roundtrip)
                write(od/('seed%d_checks.json'%k), check)
                require(check['passed'], 'Coordinate validation failed; no optimization or relaxed checks: '+str([k for k,v in check['checks'].items() if not v]))
                np.savez_compressed(od/('seed%d.npz'%k),theta=nt,state_ci=rebuilt.reshape(sec.shape))
                seeds.append(check); new_vectors.append(nt); new_states.append(rebuilt)
            nt = new_vectors[0]; np.save(od/'label_theta.npy',nt)
            np.savez_compressed(od/'frame_and_reference.npz',Q_from_stage4=q,mo_coeff_aligned=cnew,
                    overlap_ao=s,h1_mo=hnew,eri_chemist=enew,enuc=z['enuc'],full_ci_aligned=newf)
            pair_rmse = max(float(np.sqrt(np.mean((new_vectors[i]-new_vectors[j])**2))) for i in range(3) for j in range(i))
            spread = max(x['new_E_total_Eh'] for x in seeds)-min(x['new_E_total_Eh'] for x in seeds)
            pair_fidelity = min(float((new_states[i]@new_states[j])**2 / ((new_states[i]@new_states[i])*(new_states[j]@new_states[j]))) for i in range(3) for j in range(i))
            require(pair_rmse <= 5e-4 and spread <= 1e-8 and pair_fidelity >= 1-1e-6, 'Three-seed repeatability no longer meets limits')
            detail = {'task':task,'status':'COORDINATE_EQUIVALENCE_PASSED','source_result_sha256':sha(d/'result.json'),
                'source_label_sha256':sha(d/'label_theta.npy'),'new_label_sha256':sha(od/'label_theta.npy'),
                'source_reference_sha256':sha(d/'reference_gauge.npz'), 'frame_reference_sha256':sha(od/'frame_and_reference.npz'),
                'Q_determinant':float(np.linalg.det(q)),'blocks':blocks,'MO_orthogonality_error':orth,
                'HF_density_error':density,'independent_FCI_transform_error':errf,
                'seed_checks':seeds,'three_seed_parameter_RMSE_max':pair_rmse,'three_seed_energy_spread_Eh':spread,
                'three_seed_fidelity_min':pair_fidelity,
                'original_optimization_statuses_retained':True,'optimizer_called':False,
                'stationarity_certificate_chart':POLICY['stationarity_certificate_chart'],
                'new_chart_gradient_inf_all_below_1e5':all(x['new_gradient_inf_below_1e5_diagnostic'] for x in seeds),
                'new_parameter_coordinates':True,'same_physical_states_verified':True,
                'original_physical_pair_fidelity_invariant_by_coordinate_change':True}
            write(od/'conversion.json',detail)
            conversions[idx]={'new_theta':nt,'source_label_file':str(d/'label_theta.npy'),
                'old_label_sha256':sha(d/'label_theta.npy'),'new_label_sha256':sha(od/'label_theta.npy'),
                'conversion_file':str(od/'conversion.json'),'conversion_sha256':sha(od/'conversion.json'),
                'output_point_dir':str(od)}
            reports.append({'point_index':idx,'R_angstrom':task['R_angstrom'],'split':task['split'],
                'min_chart_sv':min(x['min_sv'] for x in blocks), 'det_Q':float(np.linalg.det(q)),
                'max_state_change_error':max(x['new_state_vs_rotated_old_max_abs'] for x in seeds),
                'max_energy_change_Eh':max(abs(x['energy_coordinate_change_Eh']) for x in seeds),
                'new_gradient_inf_max':max(x['new_gradient_inf'] for x in seeds),
                'old_gradient_inf_max':max(x['old_gradient_inf'] for x in seeds),
                'pulled_back_gradient_inf_max':max(x['gradient_pulled_back_inf'] for x in seeds),
                'new_chart_seeds_above_1e5':sum(not x['new_gradient_inf_below_1e5_diagnostic'] for x in seeds),
                'status':'PASSED_SOURCE_CHART_CERTIFICATE'})
            table(out/'points.tsv',sorted(reports,key=lambda x:x['point_index']))
            print('coordinate point %d PASS (%d/31)'%(idx,len(reports)),flush=True)
        require(all(sha(p)==h for p,h in inputs.items()),'Source changed during conversion')
        final, changed, continuity = release_dataset(dataset,out,manifest,conversions)
        shutil.copyfile(final/'training_parameter_continuity.tsv',out/'training_parameter_continuity_after.tsv')
        shutil.copyfile(dataset/'training_parameter_continuity.tsv',out/'training_parameter_continuity_before.tsv')
        report.update(status='COMPLETED_COORDINATE_RELEASE',stage='done',transformed_points=31,
             unchanged_points=575,original_point_count=606,three_seed_states_verified=93,
             dataset=str(final),release_status='READY_FOR_GAUGE_REVIEW',qualified_after_regauge=True,
             stationarity_certificate_chart=POLICY['stationarity_certificate_chart'],
             coordinate_validation_policy_changed_from_v1=True,
             new_chart_gradient_inf_all_below_1e5=all(x['new_chart_seeds_above_1e5']==0 for x in reports),
             new_chart_seeds_above_1e5=sum(x['new_chart_seeds_above_1e5'] for x in reports),
             scope_warning='Exact coordinate change, not new VQE convergence, global smoothness or ML accuracy proof.')
        rc=0
    except Exception as exc:
        report.update(status='FAILED',error=repr(exc),traceback=traceback.format_exc(),dataset=None)
    finally:
        changed_inputs=[p for p,h in inputs.items() if not Path(p).is_file() or sha(p)!=h]
        report.update(input_hashes_unchanged=not changed_inputs,changed_inputs=changed_inputs,seconds=time.perf_counter()-t0)
        if changed_inputs:
            report.update(status='FAILED',dataset=None);rc=1
            if final and final.is_dir():write(final/'INVALID_SOURCE_CHANGED.json',{'do_not_use':True})
        write(out/'status.json',report)
        for name in ('coordinate.py','regauge.py','source_lock.json'):shutil.copyfile(ROOT/name,out/name)
        archive=publish(out)
        print('regauge_status = '+report['status'],flush=True)
        print('audit_tarball = '+str(archive),flush=True)
        print('audit_KiB = %.3f'%(archive.stat().st_size/1024),flush=True)
    return rc


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--scan-suite',required=True);ap.add_argument('--dataset',required=True)
    ap.add_argument('--sector-package',required=True);ap.add_argument('--scan-package',required=True)
    ap.add_argument('--out-parent',required=True);ap.add_argument('--threads',type=int,default=1)
    a=ap.parse_args();require(1<=a.threads<=16,'threads must be 1..16');return run(a)

if __name__=='__main__':
    sys.exit(main())
