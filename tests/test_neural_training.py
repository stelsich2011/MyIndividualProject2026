import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np


spec = importlib.util.spec_from_file_location('neural_training',
    Path(__file__).resolve().parents[1] / 'scripts/training/finetune_neural_recognizer.py')
training = importlib.util.module_from_spec(spec)
spec.loader.exec_module(training)


class NeuralDatasetTests(unittest.TestCase):
    def row(self, identifier='a', group='writer1', split='train', status='visual', text='А'):
        return dict(id=identifier, group=group, split=split, status=status, text=text)

    def test_writer_cannot_appear_in_training_and_holdout(self):
        with self.assertRaisesRegex(ValueError, 'leakage'):
            training.validate_dataset([self.row(), self.row('b', split='test')], 2, {'А': 1})

    def test_drafts_and_missing_alphabet_characters_are_rejected(self):
        for row, message in [(self.row(status='proposed'), 'Unverified'),
                             (self.row(text='Щ'), 'dictionary'),
                             (self.row(text=None), 'strings')]:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                training.validate_dataset([row], 1, {'А': 1})

    def test_independent_verified_rows_and_blanks_are_accepted(self):
        rows = [self.row(), self.row('b', 'writer2', 'test', 'reviewed', '')]
        training.validate_dataset(rows, 2, {'А': 1})
        with self.assertRaisesRegex(ValueError, 'mismatch'):
            training.validate_dataset(rows, 1, {'А': 1})
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            training.validate_dataset(rows + [rows[0]], 3, {'А': 1})

    def test_training_keeps_blanks_and_never_uses_control_rows(self):
        rows = [self.row(), self.row('b', text=''), self.row('c', group='other', split='test')]
        self.assertEqual(training.training_indices(rows, 40), [0, 1])
        rows[0]['text'] = '1' * 21
        with self.assertRaisesRegex(ValueError, 'CTC sequence too short'):
            training.training_indices(rows, 40)

    def test_partial_replacement_block_keeps_known_subfields_with_parent_split(self):
        directory = Path(__file__).resolve().parents[1] / 'scripts/training'
        with patch.object(sys, 'path', [str(directory)] + sys.path):
            spec = importlib.util.spec_from_file_location('prepare_neural_test', directory / 'prepare_neural_recognizer.py')
            prepare = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(prepare)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            from oge_checker.image_io import write_image
            write_image(root / 'block.png', np.full((300, 1800, 3), 255, np.uint8))
            row = dict(id='page:replacements', kind='block', text=None, status='ambiguous',
                       split='test', group='writer', image='block.png', replacement_reviewed=True,
                       replacement_labels=[dict(row=0, side=0, number=None, answer='45')])
            records = list(prepare.line_records([row], root))
            self.assertEqual(len(records), 11)
            self.assertEqual(len({record['id'] for record, _ in records}), 11)
            self.assertTrue(all(record['split'] == 'test' and record['group'] == 'writer' for record, _ in records))
            self.assertEqual([record['text'] for record, _ in records if record['field'] == 'replacement_0_0_answer'], ['45'])
            self.assertFalse(any(record['field'] == 'replacement_0_0_number' for record, _ in records))
            self.assertTrue(all(crop.size for _, crop in records))


if __name__ == '__main__':
    unittest.main()
