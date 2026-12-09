"""Pointwise inference with the historical PES/dynamics Transformer; do not use the grouped-source checkpoints here."""
import argparse,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0,str(ROOT/"models"/"main17"))
    from network import TransformerModel
    model=TransformerModel(14,303,64,2,2,.5)
    model.load_state_dict(torch.load(str(a.checkpoint),weights_only=True,map_location="cpu"),strict=True);model.eval()
    with np.load(ROOT/"test_inputs"/"main17"/"inputs.npz",allow_pickle=False) as z:
        x=torch.from_numpy(z["X"]);ids={k:z[k] for k in ("index","sample_id","R_angstrom","task")}
    # The archived nn.Transformer uses sequence-first dimensions. Evaluate each geometry
    # alone, as for a single energy/force call; concatenating records would change its context.
    with torch.inference_mode():result=torch.cat([model(row[None,:]) for row in x]).numpy()
    if not np.isfinite(result).all():raise ValueError("Nonfinite outputs")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("xb") as f:np.savez_compressed(f,theta_pred_padded=result,**ids)
    print("Wrote",result.shape,"padded pointwise predictions; this is not the historical training-batch trace.")

if __name__=="__main__":main()
