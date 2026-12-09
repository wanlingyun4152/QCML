"""Report all integer label budgets through 20, including 17, 18 and 19."""
import argparse,concurrent.futures,multiprocessing
from pathlib import Path
from run_size import ROOT,fit_job,load
def main():
    g=load(ROOT/'threshold_gap.json')
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=3);ap.add_argument('--out',type=Path,default=ROOT/'runs');a=ap.parse_args()
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn')) as ex:
        tasks=[(str(a.out.resolve()),scheme,k,seed) for k in g['sizes'] for scheme in ('grid','nested') for seed in (0,1,2)]
        for result in ex.map(fit_job,tasks):print('completed',*result,flush=True)
if __name__=='__main__':main()
