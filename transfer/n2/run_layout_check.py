"""Check the same predetermined even-grid selection at 4, 6 and 24 labels as well.
Extends coverage of the second design; does not change the primary protocol."""
import argparse, concurrent.futures,multiprocessing
from pathlib import Path
from run_size import ROOT,fit_job,load
def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=2)
    p.add_argument('--out',type=Path,default=ROOT/'runs');a=p.parse_args()
    cfg=load(ROOT/'layout_extension.json')
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn')) as ex:
        futures=[ex.submit(fit_job,(str(a.out.resolve()),'grid',k,s)) for k in cfg['additional_grid_sizes'] for s in [0,1,2]]
        for f in concurrent.futures.as_completed(futures):print('finished',*f.result(),flush=True)
if __name__=='__main__':main()
