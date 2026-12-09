"""Load immutable targets encoded with the original source feature definitions."""
from pathlib import Path
import numpy as np
from .io import ROOT,checked,read_json,require,sha256
from descriptors import encode,feature_names,source_schema,NUMERIC


def metadata(task,root):
    root=Path(root).resolve();m=read_json(root/'manifest.json')
    require(m['format']=='QCML_original_inputs_target_v1' and m['task']==task,'Wrong target dataset')
    require(m['source_schema_sha256']==sha256(ROOT/'source_schema.json'),'Source normalizer/schema changed')
    require(m['numeric_features']==NUMERIC and m['input_features']==feature_names(m['input_dim']==16),
            'Original feature order changed')
    require(m['input_dim']==(14 if m['system']=='LiH' else 16),'Wrong category extension')
    require(m['source_scaler']==source_schema()['scaler'],'Original training-set scaler changed')
    require(m['target_scaler_fitted'] is False,'A target-specific scaler is not allowed')
    return root,m


def check_prepared_manifest(plan,task):
    checked(Path(plan['datasets'][task])/'manifest.json',plan['dataset_identity'][task]['manifest_sha256'])


def load_split(task,root,split,allow_test=False):
    require(split in ('train','val','test'),'Unknown split')
    require(split!='test' or allow_test,'Test amplitudes are locked until validation checkpoint selection')
    root,m=metadata(task,root);name=split+'.npz';digest=m['files_sha256'][name]
    checked(root/name,digest)
    with np.load(root/name,allow_pickle=False) as z:
        require(set(z.files)=={'X','numeric_raw','theta','index','R_angstrom','sample_id'},'Array schema changed')
        x,numeric,y,index,R,ids=[z[k].copy() for k in ['X','numeric_raw','theta','index','R_angstrom','sample_id']]
    n=m['counts'][split];d=m['n_parameters'];inp=m['input_dim']
    require(x.shape==(n,inp) and numeric.shape==(n,8) and y.shape==(n,d),'Target dimensions changed')
    require(index.shape==(n,) and len(set(index.tolist()))==n and np.all(np.diff(R)>0),'Repeated/unordered geometries')
    require(np.isfinite(y).all() and np.isfinite(x).all(),'Nonfinite input/amplitudes')
    require(np.array_equal(R,numeric[:,0]),'Coordinate mismatch')
    require(np.array_equal(x,encode(numeric,m['system'],expanded=inp==16)),
            'Inputs do not reproduce original source encoding and normalization')
    require(np.all(numeric[:,1]==2*m['n_spatial']) and np.all(numeric[:,2]==d) and
            np.all(numeric[:,5]==m['n_electrons']),'Original numeric descriptor semantics changed')
    require(np.array_equal(index,np.asarray(m['split_indices'][split])),'Split identities changed')
    return {'x':x,'raw':numeric,'y':y,'index':index,'sample_id':ids,
            'array_sha256':digest,'task':task,'split':split}


def train_val(task,root):
    data={s:load_split(task,root,s) for s in ('train','val')}
    require(not(set(data['train']['index'])&set(data['val']['index'])),'Training/validation overlap')
    require(not(set(data['train']['raw'][:,0])&set(data['val']['raw'][:,0])),'Geometry leakage')
    return data


def parameter_metrics(prediction,target):
    require(prediction.shape==target.shape and np.isfinite(prediction).all(),'Invalid predicted amplitudes')
    error=np.asarray(prediction,dtype=np.float64)-target
    return {'samples':len(error),'valid_parameters':int(error.size),'parameter_MSE':float(np.mean(error**2)),
            'parameter_RMSE':float(np.sqrt(np.mean(error**2))),'parameter_MAE':float(np.mean(abs(error))),
            'parameter_max_abs_error':float(np.max(abs(error))),'zero_labels_included':True}
