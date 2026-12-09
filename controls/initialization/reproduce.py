#!/usr/bin/env python3
"""Clone the fixed inputs to a new directory and repeat both scratch controls."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

ROOT=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['status','reproduce','pack']);p.add_argument('--out',type=Path);a=p.parse_args()
    if a.action=='status':
        print((ROOT/'comparison/status.json').read_text());return
    if a.action=='pack':
        dest=a.out.expanduser().resolve() if a.out else ROOT.parent/(ROOT.name+'_results.zip')
        if ROOT==dest or ROOT in dest.parents:raise ValueError('Archive must be outside the run directory')
        hashes={}
        with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for path in sorted(ROOT.rglob('*')):
                if not path.is_file() or '__pycache__' in path.parts or path.suffix in ['.pyc','.tmp']:continue
                if path.relative_to(ROOT).parts[0] in ['downloads','helpers']:continue
                name=str(path.relative_to(ROOT));data=path.read_bytes();hashes[name]=hashlib.sha256(data).hexdigest();z.writestr(name,data)
            z.writestr('archive_sha256.json',json.dumps(hashes,indent=2))
        with zipfile.ZipFile(dest) as z:
            if z.testzip() is not None:raise ValueError('Archive CRC failed')
        print('RESULT_ARCHIVE='+str(dest));return
    if a.out is None:p.error('reproduce requires --out /absolute/path/to/new_directory')
    out=a.out.expanduser().resolve()
    if out.exists():raise ValueError('Choose a new output directory: '+str(out))
    if ROOT in out.parents:raise ValueError('Use an output directory outside this package')
    out.mkdir(parents=True)
    for name in ['controlled_comparison.py','make_fci_reference.py','make_report.py','reproduce.py','run.sh']:
        shutil.copyfile(ROOT/name,out/name)
    shutil.copytree(ROOT/'source',out/'source');shutil.copytree(ROOT/'finetune',out/'finetune')
    commands=[['controlled_comparison.py','prepare'],['controlled_comparison.py','train'],
              ['make_fci_reference.py'],['controlled_comparison.py','evaluate'],['make_report.py']]
    for command in commands:subprocess.run([sys.executable,'-u','-B']+command,cwd=out,check=True)
    print('REPRODUCTION_COMPLETE='+str(out))


if __name__=='__main__':main()
