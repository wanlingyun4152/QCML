"""Verify every shipped file and validate the four label-free test designs (NumPy only)."""
import argparse, csv, hashlib, json, sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
SPECS={"main17":(798,14,303),"joint17":(605,14,303),"n2":(9,16,135),"lih_631gstar":(30,14,434)}
KEYS={"X","numeric_raw","index","R_angstrom","sample_id","task"}

def need(flag, msg):
    if not flag:
        raise ValueError(msg)

def read(p):
    return json.loads(p.read_text(encoding="utf8"))

def run(root, files=True):
    if files:
        checks=(root/"SHA256SUMS").read_text(encoding="utf8").splitlines()
        for entry in checks:
            digest, name=entry.split("  ",1)
            p=root/name
            need(p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==digest, "Failed SHA256: "+name)
        print("Verified",len(checks),"distributed file hashes.")
    for name,(rows,dim,outdim) in SPECS.items():
        loc=root/"test_inputs"/name
        schema=read(loc/"schema.json")
        need((schema["records"],schema["input_dim"],schema["output_dim"])==(rows,dim,outdim),name+" schema")
        need(schema["labels_included"] is False and len(schema["input_features"])==dim,name+" feature schema")
        with np.load(loc/"inputs.npz",allow_pickle=False) as z:
            need(set(z.files)==KEYS,name+" unexpected array keys")
            x,y,idx,r,ids,task=[z[k] for k in ("X","numeric_raw","index","R_angstrom","sample_id","task")]
            need(x.shape==(rows,dim) and y.shape==(rows,8) and np.isfinite(x).all() and np.isfinite(y).all(),name+" inputs")
            need(idx.shape==r.shape==ids.shape==task.shape==(rows,) and len(set(idx))==len(set(ids))==rows,name+" ids")
            need(np.allclose(r,y[:,0]),name+" R")
            mean,scale=(np.array(schema["scaler"][k]) for k in ("mean","scale"))
            np.testing.assert_allclose((y-mean)/scale,x[:,:8],rtol=1e-5,atol=1e-6)
            need(np.isin(x[:,8:],[0,1]).all() and np.all(x[:,8:].sum(1)==1),name+" category")
            with (loc/"geometries.csv").open(encoding="utf8",newline="") as f:
                table=list(csv.DictReader(f))
            need([q["sample_id"] for q in table]==ids.tolist(),name+" CSV row order")
            np.testing.assert_allclose([[float(q[col]) for col in schema["numeric_features"]] for q in table],y)
            if name in ("n2","lih_631gstar"):
                held=read(root/"transfer"/name/"selected_geometry.json")
                group=[set(held["train"]["indices"]),set(held["validation"]["indices"]),set(idx.tolist())]
                need(tuple(map(len,group))==((10,9,9) if name=="n2" else (5,3,30)),name+" partition sizes")
                need(len(set.union(*group))==sum(map(len,group)),name+" split overlap")
                need(idx.tolist()==held["test_indices"],name+" test order");np.testing.assert_allclose(held["test_R_angstrom"],r)
                pos=schema["input_features"].index("system_N2" if name=="n2" else "system_LiH")
                need((x[:,pos]==1).all(),name+" molecular ID")
            else:
                need(len(set(task))==17,name+" tasks")
        print("%-14s %3d test rows, %d inputs, %d model outputs; labels absent"%(name,rows,dim,outdim))
    traj=read(root/"test_inputs/dynamics/lih_initial_conditions.json")
    need(traj["steps"]==3200 and traj["dt_au"]==2.5 and traj["atom_order"]==["Li","H"],"LiH NVE inputs")
    print("Input checks passed.")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--inputs-only",action="store_true",help="Skip source file hashes (e.g., after editing the code).")
    a=p.parse_args()
    run(a.root.resolve(),not a.inputs_only)
