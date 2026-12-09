"""Predict target VQE amplitudes from the distributed descriptors and an external fine-tuned state_dict."""
import argparse, json, sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
TASKS=("n2","lih_631gstar")

def model_inputs(task,checkpoint):
    import torch
    location=ROOT/"transfer"/task
    sys.path.insert(0,str(location/"engine"))
    from ft.model import FeatureTransformer
    from ft.io import read_weights
    schema=json.loads((ROOT/"test_inputs"/task/"schema.json").read_text())
    arch=json.loads((location/"protocol.json").read_text())["architecture"]
    model=FeatureTransformer(schema["input_dim"],schema["output_dim"],**arch)
    model.load_state_dict(read_weights(checkpoint),strict=True)
    model.eval()
    with np.load(ROOT/"test_inputs"/task/"inputs.npz",allow_pickle=False) as f:
        values={k:f[k] for k in ("X","index","R_angstrom","sample_id")}
    return model,values

def main():
    import torch
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task",choices=TASKS,required=True)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(1)
    model,data=model_inputs(a.task,a.checkpoint)
    x=torch.from_numpy(data.pop("X"))
    with torch.inference_mode():pred=model(x).cpu().numpy()
    if not np.isfinite(pred).all(): raise ValueError("Nonfinite amplitudes")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("xb") as f:np.savez_compressed(f,theta_pred=pred,**data)
    print("Wrote %d x %d predicted amplitudes to %s"%(*pred.shape,a.out))

if __name__=="__main__":main()
