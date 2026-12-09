"""Snapshot/restart/archive checks; synthetic fixtures are not model results."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import qcml14 as cli
from ft.io import object_hash,read_json,write_json


class RunLifecycleTests(unittest.TestCase):
    def test_preparation_snapshots_inputs_without_modifying_package(self):
        paths={task:str(ROOT/'inputs'/task) for task in ['lih_631gstar','n2']}
        source=read_json(ROOT/'source17.json')
        entries=[{'seed':0,'checkpoint':'external-source.pt','weights_sha256':'synthetic-test-only'}]
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'run'
            with patch.object(cli,'preflight',return_value=('synthetic-package-id',paths)), \
                 patch.object(cli,'source_entries',return_value=(source,entries)), \
                 patch.object(cli,'ROOT',Path(tmp)/'not-the-package'):
                # Only the active_run pointer is redirected; actual source schema stays fixed.
                (Path(tmp)/'not-the-package').mkdir()
                cli.prepare(out_root=out)
            plan=read_json(out/'plan.json')
            for task,path in paths.items():
                snap=Path(plan['datasets'][task]);self.assertEqual(snap,out/'input_snapshot'/task)
                self.assertEqual((snap/'train.npz').read_bytes(),(Path(path)/'train.npz').read_bytes())
                self.assertEqual(plan['dataset_identity'][task]['manifest_sha256'],
                                 hashlib.sha256((snap/'manifest.json').read_bytes()).hexdigest())
            with patch.object(cli,'identity',return_value='synthetic-package-id'):
                cli.load_plan(out)
                changed=read_json(out/'plan.json');changed['tasks']=['n2'];write_json(out/'plan.json',changed)
                with self.assertRaisesRegex(ValueError,'Plan changed'):cli.load_plan(out)

    def test_result_archive_contains_input_arrays_and_verifiable_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'run';(root/'input_snapshot').mkdir(parents=True)
            (root/'input_snapshot'/'test.npz').write_bytes(b'synthetic array fixture')
            write_json(root/'summary.json',{'status':'INCOMPLETE'})
            (root/'active.lock').write_text('not an archived result')
            dest=cli.pack(root)
            with zipfile.ZipFile(dest) as archive:
                hashes=json.loads(archive.read('archive_sha256.json'))
                self.assertIn('input_snapshot/test.npz',hashes)
                self.assertNotIn('active.lock',archive.namelist())
                for name,value in hashes.items():self.assertEqual(hashlib.sha256(archive.read(name)).hexdigest(),value)

    def test_early_interruption_is_retained_and_restarted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'run';folder=root/'lih_631gstar'/'seed0';folder.mkdir(parents=True)
            (folder/'early.json').write_text('{}')
            plan={'entries':[{'task':'lih_631gstar','seed':0}]}
            def train(plan,entry,out,threads):
                out.mkdir(parents=True,exist_ok=False)
                return {'status':'TRAINED_VALIDATION_SELECTED'}
            with patch.object(cli,'load_plan',return_value=(root,plan)), \
                 patch('ft.train.train_one',side_effect=train),patch.object(cli,'evaluate',return_value={}):
                self.assertEqual(cli.worker(root,0),0)
            self.assertEqual(read_json(folder/'status.json')['status'],'COMPLETED')
            self.assertEqual(len(list((root/'interrupted').rglob('early.json'))),1)

    def test_duplicate_task_selection_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'only once'):cli.dataset_paths(['n2','n2'])


if __name__=='__main__':unittest.main()
