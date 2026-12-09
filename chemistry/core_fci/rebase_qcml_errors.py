#!/usr/bin/env python3
"""Compare real archived QCML total energies to the revised reference. No PDF digitization."""
import argparse
from collections import defaultdict
import csv
from decimal import Decimal as D
import math
from pathlib import Path


def load(path):
    with path.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def save(path,rows):
    with path.open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)


def main(pred,reference,out):
    ref={(r['task'],D(r['R_angstrom'])):r for r in load(reference)}
    if len(ref)!=3987:raise ValueError('Expected all 3,987 corrected legacy reference records.')
    src=load(pred); out_rows=[]; seen=set(); by_task=defaultdict(list)
    expected={'task','R_angstrom','E_QCML_Eh'}
    if not src or not expected.issubset(src[0]):
        raise ValueError('Prediction CSV requires task,R_angstrom,E_QCML_Eh columns and at least one data row.')
    for r in src:
        raw_R=D(r['R_angstrom']); R=raw_R.quantize(D('.01')); key=r['task'],R
        if abs(raw_R-R)>D('1e-8') or key in seen or key not in ref:
            raise ValueError(f'Off-grid, duplicate or unmatched prediction: {key}')
        ec=D(r['E_QCML_Eh']); s=ref[key]
        ev=D(s['VQE_archived_Eh']);e0=D(s['FCI_archived_Eh']);e1=D(s['FCI_release_Eh'])
        if not ec.is_finite() or abs(ec-e1)>D('.5'):
            raise ValueError(f'Wrong units, geometry or energy offset: {key}')
        delta=(ec-e1)*1000
        result=dict(task=key[0],R_angstrom=R,global_row=s['global_row'],E_QCML_Eh=ec,E_VQE_Eh=ev,
            E_FCI_old_Eh=e0,E_FCI_updated_Eh=e1,QCML_minus_old_FCI_mHa=(ec-e0)*1000,
            QCML_minus_updated_FCI_mHa=delta,QCML_minus_VQE_mHa=(ec-ev)*1000,
            VQE_minus_updated_FCI_mHa=(ev-e1)*1000,FCI_entry_updated=s['FCI_entry_to_update'],
            below_FCI_beyond_1e_7_Eh='yes' if ec-e1<D('-1e-7') else 'no')
        assert result['QCML_minus_VQE_mHa']+result['VQE_minus_updated_FCI_mHa']==delta
        out_rows.append(result);seen.add(key);by_task[key[0]].append(result)
    summary=[]
    for task,rr in sorted(by_task.items()):
        rmse=lambda field:math.sqrt(math.fsum(float(r[field])**2 for r in rr)/len(rr))
        summary.append(dict(task=task,matched_prediction_rows=len(rr),
          predicted_rows_at_updated_FCI=sum(r['FCI_entry_updated']=='yes' for r in rr),
          RMSE_QCML_to_old_FCI_mHa=rmse('QCML_minus_old_FCI_mHa'),RMSE_QCML_to_updated_FCI_mHa=rmse('QCML_minus_updated_FCI_mHa'),
          below_recomputed_FCI_count=sum(r['below_FCI_beyond_1e_7_Eh']=='yes' for r in rr)))
    out.mkdir(parents=True,exist_ok=False)
    save(out/'qcml_energy_errors_rebased.csv',out_rows);save(out/'qcml_error_summary_by_task.csv',summary)
    print(f'MATCHED {len(out_rows)} prediction rows in {len(summary)} tasks; inspect each below-FCI flag before plotting.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--predictions',type=Path,required=True);p.add_argument('--reference',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();main(a.predictions,a.reference,a.out)
