"""Apply the geometry-grouped 17-task Transformer or SchNet-inspired GNN to the shipped core test set."""
import argparse,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

def prepare_data(xfile,model):
    from qrev.graphs import graph_features
    with np.load(xfile,allow_pickle=False) as f:data={k:f[k] for k in ("X","R_angstrom","task","sample_id","index")}
    X=data.pop("X")
    if model=="gnn":
        systems=[task.split("/")[-1] for task in data["task"]]
        extras=np.stack([graph_features(s,r) for s,r in zip(systems,data["R_angstrom"])])
        X=np.concatenate((X,extras),axis=1).astype(np.float32)
    return X,data

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",required=True,choices=["transformer","gnn"])
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    import torch
    torch.set_num_threads(1)
    code=ROOT/"models"/"joint17";sys.path.insert(0,str(code))
    from qrev.models import make_model
    from qrev.common import read_weights
    from qrev.metrics import predict
    config=json.loads((code/"configs"/("transformer.json" if a.model=="transformer" else "molecular_gnn.json")).read_text())
    x,meta=prepare_data(ROOT/"test_inputs"/"joint17"/"inputs.npz",a.model)
    model=make_model(config,x.shape[1],303);model.load_state_dict(read_weights(a.checkpoint),strict=True)
    y,_=predict(model,x,"cpu")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("xb") as f:np.savez_compressed(f,theta_pred_padded=y,**meta)
    print("Wrote",y.shape,"padded outputs. Use the task-specific valid coordinates for scoring.")

if __name__=="__main__":main()
