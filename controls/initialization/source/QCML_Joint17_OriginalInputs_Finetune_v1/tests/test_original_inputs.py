"""Meaningful input/transfer tests; random fixtures are not scientific results."""
import ast
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import descriptors as d
import qcml14 as cli
from ft.model import FeatureTransformer,initialize_target,is_backbone,predict,set_stage
from ft.data import train_val,load_split
from ft.train import fit_arrays,seed_all,DEFAULT_TRAINING
from source_model_reference import FeatureTransformer as OriginalTransformer

ARCH={'d_model':64,'heads':2,'layers':2,'ff_dim':256,'dropout':.1}


class OriginalInputsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):seed_all(814,1)

    def test_source_schema_and_scaler_are_original_bytes(self):
        self.assertEqual(hashlib.sha256((ROOT/'source_schema.json').read_bytes()).hexdigest(),
                         '466c0156d83525f362fceec5706642f4cf65ad3bb14a84de6c5fd8ce983f8ded')
        s=d.source_schema();self.assertEqual(s['scaler']['fit_count'],2777)
        raw=np.array([s['scaler']['mean'],np.asarray(s['scaler']['mean'])+np.asarray(s['scaler']['scale'])])
        x=d.encode(raw,'LiH');self.assertTrue(np.array_equal(x[:,:8],np.array([[0]*8,[1]*8],np.float32)))
        self.assertTrue(np.array_equal(x[:,8:],np.array([[0,0,0,0,0,1]]*2)))
        with self.assertRaises(ValueError):d.encode(raw,'N2')

    def test_extended_category_order_retains_the_original_fourteen_columns(self):
        raw=np.asarray([d.source_schema()['scaler']['mean']])
        for system,last in [('N2',[1,0]),('H6',[0,1])]:
            x=d.encode(raw,system,True);self.assertEqual(x.shape,(1,16))
            self.assertTrue(np.array_equal(x[0,8:14],np.zeros(6)))
            self.assertEqual(x[0,14:].tolist(),last)
        a=d.encode(raw,'LiH',False);b=d.encode(raw,'LiH',True)
        self.assertTrue(np.array_equal(a,b[:,:14]));self.assertEqual(b[0,14:].tolist(),[0,0])

    def test_all_seventeen_legacy_gate_descriptors_reproduce(self):
        with (ROOT/'audit/original_17_task_gate_descriptors.csv').open() as stream:
            rows=list(csv.DictReader(stream))
        self.assertEqual(len(rows),17)
        for row in rows:
            ansatz=row['task'].split('/')[0];n=int(row['no_qubits'])//2;occ=int(row['no_electron'])//2
            family='uccsd' if ansatz=='ucc' else 'uccgsd' if ansatz=='uccg' else 'kupccgsd'
            layers=int(ansatz[0]) if ansatz[0].isdigit() else 1
            self.assertEqual(d.legacy_gate_count(n,occ,family,layers),int(row['no_gates']),row['task'])

    def test_gate_descriptor_matches_literal_original_function(self):
        source=(ROOT/'legacy_evidence/utils.py.txt').read_text()
        node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='decompose_trottered_qubitOp')
        ns={'numpy':np,'openfermion':types.SimpleNamespace(QubitOperator=object)}
        exec(compile(ast.Module(body=[node],type_ignores=[]),'<reviewed original gate function>','exec'),ns)
        for n,occ in [(2,1),(6,2),(16,2)]:
            ops,_=d.descriptor_pool(n,occ,'uccsd');generators=[]
            for op in ops:
                terms={}
                for (x,z),c in d.jordan_wigner(op.terms).items():
                    word=tuple((q,'Y' if ((x>>q)&1 and (z>>q)&1) else 'X' if (x>>q)&1 else 'Z')
                               for q in range(2*n) if (x|z)>>q&1)
                    terms[word]=np.complex128(c)
                generators.append(types.SimpleNamespace(terms=terms))
            original=ns['decompose_trottered_qubitOp'](generators,0)
            self.assertEqual(len(original)+2*occ,d.legacy_gate_count(n,occ,'uccsd'))

    def test_JW_ladder_mapping_matches_direct_fock_anticommutation(self):
        def fermion(word,n):
            matrix=np.zeros((1<<n,1<<n),dtype=complex)
            for b in range(1<<n):
                state=b;factor=1
                for q,creation in reversed(word):
                    if ((state>>q)&1)==creation:factor=0;break
                    factor*=(-1)**(bin(state&((1<<q)-1)).count('1'));state^=1<<q
                matrix[state,b]+=factor
            return matrix
        for word in [((2,1),),((3,1),(0,0)),((2,1),(1,1),(3,0),(0,0))]:
            got=np.zeros((16,16),dtype=complex)
            for (x,z),c in d.jordan_wigner_word(word):
                for b in range(16):got[b^x,b]+=c*(1j)**bin(x&z).count('1')*(-1)**bin(z&b).count('1')
            self.assertTrue(np.allclose(got,fermion(word,4)))

    def test_original_model_forward_is_unchanged_at_fourteen_inputs(self):
        old=OriginalTransformer(14,303,**ARCH).eval();new=FeatureTransformer(14,303,**ARCH).eval()
        new.load_state_dict(old.state_dict(),strict=True);x=torch.randn(9,14)
        with torch.no_grad():self.assertTrue(torch.equal(old(x),new(x)))

    def test_inactive_new_categories_preserve_source_encoder(self):
        old=OriginalTransformer(14,303,**ARCH).eval();new=FeatureTransformer(16,303,**ARCH).eval()
        state=new.state_dict();state.update(old.state_dict());new.load_state_dict(state,strict=True)
        x=torch.randn(7,14);extended=torch.cat([x,torch.zeros(7,2)],dim=1)
        with torch.no_grad():
            error=torch.max(abs(old(x)-new(extended))).item()
        self.assertLess(error,1e-6)

    def test_transfer_copies_input_embeddings_and_resizes_only_the_head_for_LiH(self):
        source=OriginalTransformer(14,303,**ARCH).state_dict();truth=np.zeros((16,434))
        target,audit=initialize_target(source,ARCH,434,truth,0,14)
        self.assertEqual(target.head.weight.shape,(434,64));self.assertEqual(target.feature_weight.shape,(14,64))
        self.assertTrue(torch.equal(source['feature_weight'],target.feature_weight))
        self.assertTrue(torch.equal(source['feature_bias'],target.feature_bias))
        self.assertEqual(audit['copied_parameter_count'],101952);self.assertEqual(audit['copied_tensor_count'],29)
        self.assertEqual(audit['new_parameters'],['head.weight','head.bias'])

    def test_N2_adds_category_parameters_without_replacing_original_embeddings(self):
        source=OriginalTransformer(14,303,**ARCH).state_dict()
        model,audit=initialize_target(source,ARCH,135,np.zeros((35,135)),1,16)
        self.assertTrue(torch.equal(source['feature_weight'],model.feature_weight))
        self.assertEqual(model.added_feature_weight.shape,(2,64));self.assertEqual(model.head.out_features,135)
        self.assertEqual(audit['copied_parameter_count'],101952)

    def test_head_warmup_does_not_update_or_decay_source_input_embeddings(self):
        source=OriginalTransformer(14,303,**ARCH).state_dict()
        model,_=initialize_target(source,ARCH,434,np.zeros((16,434)),2,14)
        before=model.feature_weight.detach().clone();set_stage(model,True)
        self.assertFalse(model.feature_weight.requires_grad)
        opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
        opt.zero_grad();loss=model(torch.randn(16,14)).square().mean();loss.backward();opt.step()
        self.assertTrue(torch.equal(before,model.feature_weight))
        set_stage(model,False);self.assertTrue(model.feature_weight.requires_grad)

    def test_prepared_data_and_test_lock(self):
        for task,dim,counts in [('lih_631gstar',14,[16,30,30]),('n2',16,[35,9,9])]:
            root=ROOT/'inputs'/task;blocks=train_val(task,root)
            self.assertEqual(blocks['train']['x'].shape,(counts[0],dim))
            with self.assertRaises(ValueError):load_split(task,root,'test')
            test=load_split(task,root,'test',allow_test=True)
            self.assertEqual(len(test['index']),counts[2])
            self.assertFalse(set(blocks['train']['index'])&set(test['index']))

    def test_new_training_kernel_selects_and_reloads_without_test_labels_synthetic(self):
        seed_all(212,1);source=OriginalTransformer(14,303,**ARCH).state_dict();rng=np.random.default_rng(16)
        blocks={s:{'x':rng.normal(size=(n,14)).astype(np.float32),'y':rng.normal(scale=.01,size=(n,434))}
                for s,n in [('train',16),('val',30)]}
        cfg=dict(DEFAULT_TRAINING,max_epochs=4,warmup_epochs=1,minimum_epochs=4,log_every=10)
        with tempfile.TemporaryDirectory() as tmp:
            result=fit_arrays(blocks,source,ARCH,0,cfg,Path(tmp))
            self.assertTrue(result['checkpoint_reload_passed']);self.assertTrue(result['backbone_was_updated'])
            self.assertFalse(result['test_labels_opened']);self.assertGreater(result['best_epoch'],1)

    def test_source_checksum_mismatch_is_rejected(self):
        source=json.loads((ROOT/'source17.json').read_text())['seeds'][0]
        with tempfile.TemporaryDirectory() as tmp:
            trans=Path(tmp);target=trans/Path(source['default_directory']).relative_to(cli.DEFAULT_TRANS)/'best.pt'
            target.parent.mkdir(parents=True);target.write_bytes(b'wrong weights')
            with self.assertRaisesRegex(ValueError,'SHA256 mismatch'):cli.source_entries(trans)

    def test_H6_incomplete_amplitudes_are_not_guessed(self):
        from import_h6 import import_table
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);table=root/'h6.tsv';fields=['system']+d.NUMERIC+['VQE_param1']
            with table.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=fields,delimiter='\t');w.writeheader()
                for i in range(20):
                    numeric=[.8+i*.05,12,330,61486,1,6,-1,1]
                    w.writerow({'system':'H6',**dict(zip(d.NUMERIC,numeric)),'VQE_param1':0})
            with self.assertRaisesRegex(ValueError,'Missing full H6 amplitudes'):
                import_table(table,root/'out')


if __name__=='__main__':unittest.main()
