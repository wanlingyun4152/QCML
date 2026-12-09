#!/usr/bin/env python3
"""UCCSD dense-label stage4. No ML training/evaluation or MD in this package."""
import argparse
import json
import sys
from pathlib import Path
sys.dont_write_bytecode=True

def main():
    ap=argparse.ArgumentParser(description=__doc__);sp=ap.add_subparsers(dest='command',required=True)
    sp.add_parser('check-env')
    sp.add_parser('show-plan')
    p=sp.add_parser('prepare');p.add_argument('--backend',required=True);p.add_argument('--reference-suite',required=True);p.add_argument('--out-parent',required=True)
    for cmd in ('preflight','run','collect','status'):
        p=sp.add_parser(cmd);p.add_argument('--suite',required=True)
        if cmd in ('run','preflight'):p.add_argument('--threads',type=int,default=1)
        if cmd=='run':p.add_argument('--index',type=int,required=True)
    a=ap.parse_args()
    if a.command=='check-env':
        from scan4.common import environment
        info=environment();print(json.dumps(info,indent=2));print('environment_status = '+('READY' if info['ready'] else 'NOT_READY'))
        return 0 if info['ready'] else 2
    if a.command=='show-plan':
        from scan4.protocol import make_tasks,split_protocol,THRESHOLDS,OPTIMIZER
        print(json.dumps({'tasks':len(make_tasks()),'split':split_protocol(),'thresholds':THRESHOLDS,'optimizer':OPTIMIZER},indent=2));return 0
    if a.command=='prepare':
        from scan4.protocol import prepare
        prepare(a.backend,a.reference_suite,a.out_parent);return 0
    if a.command=='preflight':
        from scan4.pipeline import preflight
        preflight(a.suite,a.threads);return 0
    if a.command=='run':
        from scan4.pipeline import run_point
        return run_point(a.suite,a.index,a.threads)
    if a.command=='collect':
        from scan4.collect import collect
        collect(a.suite);return 0
    if a.command=='status':
        from scan4.collect import inspect_points
        from collections import Counter
        _,rows,_=inspect_points(a.suite)
        print(json.dumps({'suite':str(Path(a.suite).resolve()),'states':dict(Counter(r['state'] for r in rows)),
                          'verified_qualified':sum(r['label_files_verified'] for r in rows),'planned':len(rows)},indent=2))
        return 0

if __name__=='__main__':
    sys.exit(main())
