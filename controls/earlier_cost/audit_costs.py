"""Reconstruct the R1-C1 cost evidence from existing scalar records; no simulations."""
from pathlib import Path
from zipfile import ZipFile
import argparse, hashlib, json
import numpy as np
import pandas as pd

def member(z, suffix):
    names=[n for n in z.namelist() if n.endswith(suffix)]
    assert len(names)==1, suffix
    return names[0]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--vqe-archive',type=Path,required=True)
    ap.add_argument('--training-archive',type=Path,required=True)
    ap.add_argument('--source-data',type=Path,required=True)
    ap.add_argument('--output',type=Path,default=Path(__file__).resolve().parent)
    a=ap.parse_args();out=a.output;out.mkdir(parents=True,exist_ok=True)
    er=pd.read_csv(a.source_data/'transfer_energy_runs.tsv',sep='\t')
    ev=pd.read_csv(a.source_data/'transfer_predictions.tsv',sep='\t')
    group=pd.read_csv(a.source_data/'transfer_parameter_groups.tsv',sep='\t')
    er=er[(er.family=='transformer')&(er.basis=='6-31g*')&(er.role=='scratch')].copy()
    ev=ev[(ev.family=='transformer')&(ev.basis=='6-31g*')&(ev.role=='scratch')].copy()
    assert len(er)==18 and len(ev)==540
    configs={};results={};training=[]
    with ZipFile(a.training_archive) as z:
        manifest=json.loads(z.read(member(z,'server_raw/dataset_manifest.json')))
        for n in z.namelist():
            if '/runs/transformer_seed' not in n or '/basis1_n' not in n or '_scratch/' not in n:continue
            key=n.rsplit('/',1)[0]
            if n.endswith('/config.json'):configs[key]=json.loads(z.read(n))
            if n.endswith('/result.json'):results[key]=json.loads(z.read(n))
    assert len(configs)==len(results)==18
    points={};point_rows=[];optimizer_rows=[]
    with ZipFile(a.vqe_archive) as z:
        for n in z.namelist():
            if '/server_raw/effective_records/point_' not in n or not n.endswith('.json'):continue
            blob=z.read(n);d=json.loads(blob);t=d['task']
            if t['basis']!='6-31g*':continue
            h=hashlib.sha256(blob).hexdigest()
            assert h==manifest['source_results'][str(t['index'])]['result_sha256']
            sid=f"LiH|{t['basis']}|R={t['R_key']}"
            assert sid not in points and d['quality']['selected_seed']==0
            seeds=sorted(d['seeds'],key=lambda v:v['seed']);assert [s['seed'] for s in seeds]==[0,1,2]
            times=[]
            for s in seeds:
                if 'total_optimization_seconds' in s:
                    elapsed=s['total_optimization_seconds']
                    old=s['old_optimization_seconds'];polish=elapsed-old
                    # The outer recorded polish interval includes a small wrapper overhead.
                    assert 0 <= polish-s['seconds'] < .01
                else:elapsed=s['seconds'];old=elapsed;polish=0.0
                assert s['quality_passed'] and elapsed>0
                times.append(elapsed)
                optimizer_rows.append(dict(sample_id=sid,index=t['index'],seed=s['seed'],original_optimization_seconds=old,additional_polish_seconds=polish,total_optimization_seconds=elapsed))
            row=dict(sample_id=sid,index=t['index'],R_angstrom=t['R_angstrom'],split=t['split'],seed0_optimization_seconds=times[0],all_three_starts_optimization_seconds=sum(times),source_member=n,source_sha256=h,reference_source_kind=d.get('reference',{}).get('source',{}).get('kind',''))
            points[sid]=row;point_rows.append(row)
    assert len(points)==202 and len(optimizer_rows)==606
    summary=[];sets={}
    for size in [8,16,32,64,128,142]:
        entries=sorted([(k,c) for k,c in configs.items() if c['target_n']==size],key=lambda kv:kv[1]['seed'])
        assert len(entries)==3
        config=entries[0][1];fit=config['selected_train_ids'];val=config['val_ids'];ids=fit+val
        assert len(fit)==size and len(val)==30 and len(set(ids))==size+30
        assert all(points[s]['split']=='train' for s in fit) and all(points[s]['split']=='val' for s in val)
        sets[str(size)]=dict(fitting=fit,validation=val)
        times=[];errors=[];coverages=[];eval_times=[]
        for key,c in entries:
            r=results[key];seed=c['seed']
            assert c['selected_train_ids']==fit and c['val_ids']==val
            assert c['source_checkpoint'] is None and c['epochs']==3000 and c['output_dim']==434
            assert not r['source_cost_not_included_in_target_training_seconds']
            assert not r['ML_final_test_evaluated']
            e=er[(er.n_train==size)&(er.seed==seed)].iloc[0]
            assert e.best_sha256==r['best_sha256']
            v=ev[(ev.n_train==size)&(ev.seed==seed)]
            assert len(v)==30 and set(v.sample_id)==set(val)
            delta=(v.E_total_Eh-v.E_FCI_Eh).to_numpy()
            rmse=float(np.sqrt(np.mean(delta**2)))
            coverage=float(np.mean(np.abs(delta)<=0.0016))
            assert np.isclose(rmse,e.RMSE_to_FCI_Eh,rtol=1e-8,atol=1e-12)
            assert np.isclose(coverage,e['fraction_abs_FCI_error_le_0.0016'])
            times.append(r['training_seconds']);errors.append(rmse*1000);coverages.append(coverage*100)
            eval_times.append(e.eval_seconds_sum)
            training.append(dict(n_fit=size,seed=seed,training_seconds=r['training_seconds'],epochs=c['epochs'],best_epoch=r['best_epoch'],checkpoint_sha256=r['best_sha256'],energy_RMSE_mHa=rmse*1000,within_1p6_mHa_percent=coverage))
        g=group[(group.family=='transformer')&(group.basis=='6-31g*')&(group.role=='scratch')&(group.n_train==size)].iloc[0]
        assert np.isclose(np.mean(times),g.training_seconds_mean,rtol=1e-12)
        assert np.isclose(np.std(times,ddof=1),g.training_seconds_sample_SD,rtol=1e-12)
        label_cost=sum(points[s]['all_three_starts_optimization_seconds'] for s in ids)
        summary.append(dict(n_fit=size,n_validation=30,n_label_geometries=len(ids),n_reference_optimization_runs=3*len(ids),energy_RMSE_mHa_mean=np.mean(errors),energy_RMSE_mHa_SD=np.std(errors,ddof=1),within_1p6_mHa_percent_mean=np.mean(coverages),within_1p6_mHa_percent_SD=np.std(coverages,ddof=1),training_seconds_mean=np.mean(times),training_seconds_SD=np.std(times,ddof=1),label_VQE_optimization_seconds=label_cost,recorded_construction_segments_seconds_mean=label_cost+np.mean(times),three_replica_study_segments_seconds=label_cost+sum(times),state_evaluation_record_seconds_per_point_mean=np.mean(eval_times)/30))
    pd.DataFrame(summary).to_csv(out/'r1c1_cost_summary.csv',index=False)
    pd.DataFrame(point_rows).sort_values('index').to_csv(out/'vqe_point_ledger.csv',index=False)
    pd.DataFrame(optimizer_rows).sort_values(['index','seed']).to_csv(out/'vqe_optimizer_runs.csv',index=False)
    pd.DataFrame(training).to_csv(out/'training_runs.csv',index=False)
    ev.to_csv(out/'prediction_evidence.csv',index=False)
    (out/'sample_sets.json').write_text(json.dumps(sets,ensure_ascii=False,indent=2))
    provenance=dict(date='2026-10-16',case='LiH / full-orbital UCCSD / 6-31G* / Transformer from scratch',input_fields=6,output_parameters=434,neural_parameters=129138,epochs=3000,seeds=3,reference_starts_per_geometry=3,checkpoints_selected_using_30_validation_labels=True,ML_final_test_evaluated=False,new_simulations=False,source_archives=[dict(name=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in [a.vqe_archive,a.training_archive]],reference_records_matched_by_hash=202,prediction_records_recomputed=540,scope='Recorded VQE optimization intervals plus one model training interval; not complete workflow wall time.',training_timer_scope='Model initialization through all 3000 training/validation epochs and checkpoint saving; excludes data preparation and final replay checks.',excluded_or_not_matched=['RHF/orbital/integral preparation and upstream reused reference construction','dataset assembly and final model-loading checks','complete online feature preparation, neural inference and observable evaluation','queue delays and parallel makespan; identical hardware is not certified'],complete_end_to_end_speedup_established=False)
    (out/'audit_manifest.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2))
    print(pd.DataFrame(summary)[['n_fit','n_label_geometries','n_reference_optimization_runs','energy_RMSE_mHa_mean','training_seconds_mean','label_VQE_optimization_seconds','recorded_construction_segments_seconds_mean']].to_string(index=False))

if __name__=='__main__':main()
