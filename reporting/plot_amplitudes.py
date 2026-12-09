"""Plot each target QCML amplitude against bond length for one seed. No linear interpolation or fitting."""
import argparse
from pathlib import Path
import numpy as np

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pred",type=Path,required=True,help="File from scripts/predict.py")
    p.add_argument("--task",choices=["n2","lih_631gstar"],required=True)
    p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    with np.load(a.pred,allow_pickle=False) as z:r=z["R_angstrom"];theta=z["theta_pred"]
    n=135 if a.task=="n2" else 434
    if theta.shape!=(len(r),n) or len(set(r))!=len(r) or not np.isfinite(theta).all():raise ValueError("Invalid target or predictions")
    i=np.argsort(r)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with plt.rc_context({"font.family":"serif","pdf.fonttype":42}):
        fig,ax=plt.subplots(figsize=(5.2,3.4),layout="constrained")
        for j in range(n):
            ax.plot(r[i],theta[i,j],".-",ms=2,lw=.6,color=plt.cm.turbo((j*0.61803398875)%1),alpha=.84)
        ax.set(xlabel=("N–N" if a.task=="n2" else "Li–H")+" bond length (Å)",ylabel="Predicted UCCSD amplitude")
        ax.tick_params(direction="in",top=True,right=True)
        a.out.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.out,bbox_inches="tight");plt.close(fig)

if __name__=="__main__":main()
