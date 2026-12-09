"""Densify label counts with the unchanged fitting/evaluation protocol."""
from pathlib import Path
import argparse, concurrent.futures, multiprocessing
from run_size import ROOT,fit_job,load,pick
def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=3);p.add_argument('--out',type=Path,default=ROOT/'runs');a=p.parse_args()
    idx=load(ROOT/'inputs/n2/manifest.json')['split_indices']['train']
    cfg=load(ROOT/'refinement.json')
    tasks=[]
    for k in cfg['additional_sizes']:
        for s in cfg['designs']:
            if s=='grid' and pick(idx,k,'grid')==pick(idx,k,'nested'):continue
            tasks.extend((str(a.out.resolve()),s,k,j) for j in (0,1,2))
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn')) as ex:
        for r in ex.map(fit_job,tasks):print('finished',*r,flush=True)
if __name__=='__main__':main()
