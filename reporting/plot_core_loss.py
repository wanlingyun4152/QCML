"""Replot the two unsmoothed validation measures in SI Fig. S4 from six actual loss-ablation histories."""
import argparse,csv
from pathlib import Path
import numpy as np

def read(p):
    with p.open(newline="") as f: rows=list(csv.DictReader(f,delimiter=chr(9)))
    e=np.array([int(r["epoch"]) for r in rows])
    if not np.array_equal(e,np.arange(1,3001)):raise ValueError(str(p)+": expected epochs 1..3000")
    return np.array([[float(r["validation_parameter_RMSE_micro"]),float(r["validation_sample_mean_MSE"])] for r in rows])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("weighted","unweighted"):p.add_argument("--"+n,type=Path,nargs=3,required=True,metavar=("SEED0","SEED1","SEED2"))
    p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"serif","axes.linewidth":1.0,"pdf.fonttype":42})
    fig,ax=plt.subplots(1,2,figsize=(7.6,3.0),layout="constrained")
    for name,color in (("weighted","#2463a6"),("unweighted","#b95833")):
        y=np.stack([read(f) for f in getattr(a,name)])
        if not np.isfinite(y).all() or (y<=0).any():raise ValueError("Expected finite positive validation errors")
        for j,axis in enumerate(ax):axis.semilogy(range(1,3001),y.mean(0)[:,j],label=name.capitalize(),color=color,lw=1)
    for axis,label in zip(ax,["Pooled parameter RMSE","Sample-averaged MSE"]):
        axis.set(xlabel="Epoch",ylabel=label);axis.tick_params(direction="in",which="both",top=True,right=True);axis.legend(frameon=False)
    a.out.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.out,bbox_inches="tight");plt.close(fig)

if __name__=="__main__":main()
