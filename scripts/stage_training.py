"""Combine this source tree with a hash-verified private archive in a NEW external training directory."""
import argparse, hashlib, json, shutil, stat, tempfile, zipfile
from pathlib import Path, PurePosixPath
from predict import ROOT,TASKS

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(2**20),b""):h.update(block)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task",choices=TASKS,required=True)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--work-dir",type=Path,required=True,help="New directory outside the distributed source tree.")
    a=p.parse_args();out=a.work_dir.resolve()
    if out==ROOT or ROOT in out.parents or out.exists():p.error("Choose a NEW directory outside this package.")
    expected=json.loads((ROOT/"release_cases.json").read_text())["target_source_archives"][a.task]
    if digest(a.archive)!=expected["sha256"]:p.error("Archive integrity check failed; expected "+expected["filename"])
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".qcml-stage-",dir=str(out.parent)) as tmp:
        staging=Path(tmp)/"stage"
        shutil.copytree(ROOT/"transfer"/a.task,staging)
        prefix=("inputs",a.task)
        allowed_weights={("source17","transformer","seed"+str(s),"best.pt") for s in range(3)}
        seen=set()
        with zipfile.ZipFile(a.archive) as z:
            for entry in z.infolist():
                parts=PurePosixPath(entry.filename).parts
                if entry.is_dir() or len(parts)<2:continue
                sub=parts[1:]
                if sub[:2]!=prefix and sub not in allowed_weights:continue
                if any(v in ("",".","..","/") or ":" in v or chr(92) in v for v in sub) or stat.S_ISLNK(entry.external_attr>>16) or sub in seen:raise ValueError("Unsafe archive member")
                seen.add(sub);dst=staging.joinpath(*sub);dst.parent.mkdir(parents=True,exist_ok=True)
                with z.open(entry) as fin,dst.open("xb") as fout:shutil.copyfileobj(fin,fout)
        manifest=json.loads((staging/"inputs"/a.task/"manifest.json").read_text())
        for name,want in manifest["files_sha256"].items():
            if digest(staging/"inputs"/a.task/name)!=want:raise ValueError("Target input checksum mismatch: "+name)
        protocol=json.loads((staging/"protocol.json").read_text())
        for s in range(3):
            src=staging/"source17"/"transformer"/("seed%d"%s)/"best.pt"
            if digest(src)!=protocol["source_sha256"][str(s)]:raise ValueError("Pretraining checkpoint mismatch")
        staging.rename(out)
    print("Verified target inputs and three source checkpoints; staged at",out)

if __name__=="__main__":main()
