"""Apply the SI neural-inference timing protocol to one task and one external target checkpoint."""
import argparse, csv, sys, time
from pathlib import Path
import numpy as np
from predict import model_inputs,TASKS

def main():
    import torch
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task",required=True,choices=TASKS)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--repeats",type=int,default=30)
    a=p.parse_args()
    if a.repeats<1:p.error("--repeats must be positive")
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    model,data=model_inputs(a.task,a.checkpoint); x=data["X"]
    out=csv.writer(sys.stdout);out.writerow(["task","prepared_rows","median_seconds","minimum_seconds","maximum_seconds","repeats"])
    for n in (1,len(x),202):
        tensor=torch.from_numpy(np.tile(x,(int(np.ceil(n/len(x))),1))[:n])
        with torch.inference_mode():
            for _ in range(10):model(tensor)
            samples=[]
            for _ in range(a.repeats):
                start=time.perf_counter();model(tensor);samples.append(time.perf_counter()-start)
        out.writerow([a.task,n,np.median(samples),min(samples),max(samples),a.repeats])

if __name__=="__main__":main()
