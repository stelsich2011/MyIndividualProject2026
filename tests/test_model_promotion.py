import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


class ModelPromotionTests(unittest.TestCase):
    def setUp(self):
        directory = Path(__file__).resolve().parents[1] / 'scripts/training'
        spec = importlib.util.spec_from_file_location('promotion_data', directory/'handwriting_data.py')
        self.data = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.data)
        spec = importlib.util.spec_from_file_location('promotion_command', directory/'promote_handwriting.py')
        self.command = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {'handwriting_data':self.data}):
            spec.loader.exec_module(self.command)
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.original_cwd = Path.cwd()
        os.chdir(self.root)
        self.destination, self.candidate = self.root/'models', self.root/'candidate'
        self.destination.mkdir()
        self.candidate.mkdir()
        for folder, value in ((self.destination,b'original'),(self.candidate,b'candidate')):
            for name in ('digits_svm.xml','digits_neighbors.npz'):
                (folder/name).write_bytes(value)
        (self.destination/'numeric_model.json').write_text('{"policy":{}}',encoding='utf-8')
        (self.root/'ocr_profile.json').write_text('{"numeric_model":"old"}',encoding='utf-8')
        self.dataset = self.root/'annotations.jsonl'
        self.dataset.write_text('{"pdf":"full_pdf.pdf","page":1,"split":"train"}\n',encoding='utf-8')
        training=dict(include_proposed=False,dataset_sha256=self.data.digest(self.dataset),
                      class_ids={str(n):n for n in range(10)}|{',':10,'-':11},feature='HOG',c=12,gamma=.5,
                      training_counts={'0':10},seed=42)
        (self.candidate/'model.json').write_text(json.dumps(training),encoding='utf-8')
        before={name:dict(total=10,correct=7) for name in ('validation_nonempty','test_nonempty','validation_blank','test_blank')}
        after={k:dict(v,correct=8) for k,v in before.items()}
        self.evaluation=dict(dataset_sha256=training['dataset_sha256'],method='fixture',models={
            'baseline':dict(svm_sha256=self.data.digest(self.destination/'digits_svm.xml'),neighbors_sha256=self.data.digest(self.destination/'digits_neighbors.npz'),metrics=before),
            'candidate':dict(svm_sha256=self.data.digest(self.candidate/'digits_svm.xml'),neighbors_sha256=self.data.digest(self.candidate/'digits_neighbors.npz'),metrics=after)})
        self.report=self.root/'evaluation.json'

    def tearDown(self):
        os.chdir(self.original_cwd)
        self.temp.cleanup()

    def run_command(self):
        self.report.write_text(json.dumps(self.evaluation),encoding='utf-8')
        with patch.object(sys,'argv',['promote','--candidate',str(self.candidate),'--evaluation',str(self.report),'--dataset',str(self.dataset),'--destination',str(self.destination)]), \
                patch('sys.stdout',new_callable=io.StringIO), patch('sys.stderr',new_callable=io.StringIO):
            self.command.main()

    def test_changed_neighbors_and_worse_validation_block_promotion(self):
        (self.candidate/'digits_neighbors.npz').write_bytes(b'corrupted')
        with self.assertRaises(SystemExit):
            self.run_command()
        self.assertEqual((self.destination/'digits_svm.xml').read_bytes(),b'original')
        (self.candidate/'digits_neighbors.npz').write_bytes(b'candidate')
        self.evaluation['models']['candidate']['metrics']['validation_nonempty']['correct']=6
        with self.assertRaises(SystemExit):
            self.run_command()
        self.assertEqual((self.destination/'digits_svm.xml').read_bytes(),b'original')

    def test_write_failure_restores_previous_weights_metadata_and_profile(self):
        copy = self.command.shutil.copyfile
        def fail_once(source,destination):
            if Path(source)==self.candidate/'digits_neighbors.npz' and str(destination).endswith('.tmp'):
                raise OSError('simulated write failure')
            return copy(source,destination)
        with patch.object(self.command.shutil,'copyfile',side_effect=fail_once), self.assertRaisesRegex(OSError,'write failure'):
            self.run_command()
        self.assertEqual((self.destination/'digits_svm.xml').read_bytes(),b'original')
        self.assertEqual((self.destination/'digits_neighbors.npz').read_bytes(),b'original')
        self.assertEqual(json.loads((self.destination/'numeric_model.json').read_text()),{'policy':{}})
        self.assertEqual(json.loads((self.root/'ocr_profile.json').read_text()),{'numeric_model':'old'})


if __name__ == '__main__':
    unittest.main()
