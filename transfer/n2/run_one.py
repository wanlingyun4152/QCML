"""Fine-tune one chosen size and layout from the original source weights."""
from pathlib import Path
import argparse
from run_size import fit_job,ROOT
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--n',type=int,choices=range(2,36),required=True,metavar='2..35')
    p.add_argument('--layout',choices=['grid','nested'],required=True);p.add_argument('--seed',type=int,choices=[0,1,2],required=True)
    p.add_argument('--out',type=Path,default=ROOT/'runs');a=p.parse_args()
    print(fit_job((str(a.out.resolve()),a.layout,a.n,a.seed)))
