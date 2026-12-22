from copy import deepcopy
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

directory = Path(__file__).resolve().parents[1] / 'scripts/training'
spec = importlib.util.spec_from_file_location('handwriting_data', directory / 'handwriting_data.py')
data = importlib.util.module_from_spec(spec)
spec.loader.exec_module(data)


class HandwritingTrainingTests(unittest.TestCase):
    def row(self, identifier, writer, duplicate, split='train'):
        return dict(id=identifier, page_id=identifier, writer_group=writer, duplicate_group=duplicate,
                    field='answer_01', split=split, group=writer, status='visual', text='7', symbols=[])

    def test_same_writer_and_duplicate_pages_stay_together_including_legacy_test(self):
        rows = [self.row('a', 'writer1', 'image1'), self.row('b', 'writer1', 'image2'),
                self.row('c', 'writer2', 'image2'), self.row('d', 'writer3', 'image3'),
                self.row('e', 'writer4', 'image4'), self.row('f', 'writer5', 'image5')]
        rows[0]['legacy_holdout'] = True
        data.assign_splits(rows)
        self.assertEqual({r['split'] for r in rows[:3]}, {'test'})
        self.assertEqual(len({r['group'] for r in rows[:3]}), 1)
        data.validate_rows(rows)
        again = deepcopy(rows)
        data.assign_splits(again)
        self.assertEqual(rows, again)

    def test_leakage_and_duplicate_identifiers_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Утечка'):
            data.validate_rows([self.row('a', 'writer1', 'd1'), self.row('b', 'writer1', 'd2', 'test')])
        with self.assertRaisesRegex(ValueError, 'Повторный'):
            data.validate_rows([self.row('a', 'w', 'd'), self.row('a', 'w', 'd')])

    def test_control_budget_counts_pages_instead_of_writer_groups(self):
        rows = [self.row(str(i), 'large' if i < 50 else str(i), str(i)) for i in range(100)]
        data.assign_splits(rows)
        data.validate_rows(rows)
        self.assertEqual(sum(r['split'] == 'test' for r in rows), 10)
        self.assertEqual(sum(r['split'] == 'validation' for r in rows), 5)
        self.assertEqual({r['split'] for r in rows[:50]}, {'train'})

    def test_protected_test_pages_take_priority_inside_control_budget(self):
        rows = [self.row(str(i), str(i), str(i)) for i in range(100)]
        for row in rows[:12]:
            row['legacy_holdout'] = True
        data.assign_splits(rows)
        self.assertEqual(sum(r['split'] == 'test' for r in rows), 12)
        self.assertEqual(sum(r['split'] == 'validation' for r in rows), 3)
        self.assertEqual({r['split'] for r in rows[:12]}, {'test'})

    def test_only_verified_matching_characters_are_used_and_alphabets_remain_distinct(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            image = np.full((65, 850, 3), 255, np.uint8)
            cv2.putText(image, '7', (12, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3)
            from oge_checker.image_io import write_image
            write_image(root / 'cell.png', image)
            symbol, = data.split_field(image, 'answer_01')
            row = self.row('a', 'w', 'd')
            row.update(image='cell.png', kind='line', symbols=[dict(cell=symbol['cell'], box=symbol['box'], geometry=symbol['geometry'])])
            self.assertEqual([r['label'] for r in data.samples([row], root, 'numeric')], ['7'])
            row['status'] = 'proposed'
            self.assertFalse(list(data.samples([row], root, 'numeric')))
            self.assertEqual(len(list(data.samples([row], root, 'numeric', True))), 1)
            row.update(status='reviewed', text='77')
            self.assertFalse(list(data.samples([row], root, 'numeric')))
            row.update(text='А', cells=[None])
            self.assertFalse(list(data.samples([row], root, 'all')))
            row.pop('cells')
            self.assertEqual(len(list(data.samples([row], root, 'cyrillic'))), 1)
            self.assertFalse(list(data.samples([row], root, 'latin')))
            row['text'] = 'A'
            self.assertFalse(list(data.samples([row], root, 'cyrillic')))
            self.assertEqual(len(list(data.samples([row], root, 'latin'))), 1)

    def test_personal_fields_use_long_grid_instead_of_merging_adjacent_letters(self):
        image = np.full((70, 1600, 3), 255, np.uint8)
        for index in range(10):
            cv2.putText(image, 'A', (index * 50 + 10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
        self.assertEqual(len(data.split_field(image, 'surname')), 10)

    def test_invalid_cells_and_path_escape_are_rejected(self):
        row = self.row('a', 'w', 'd')
        row.update(cells=['AB'], symbols=[{}])
        with self.assertRaisesRegex(ValueError, 'символов'):
            data.validate_rows([row])
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):
                data.safe_path(Path(temp) / 'dataset', '../outside.json')

    def test_training_command_preserves_numeric_ids_and_reports_unseen_test_classes_without_training(self):
        module_spec = importlib.util.spec_from_file_location('train_handwriting_command', directory / 'train_handwriting.py')
        command = importlib.util.module_from_spec(module_spec)
        with patch.dict(sys.modules, {'handwriting_data': data}):
            module_spec.loader.exec_module(command)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / 'annotations.jsonl'
            rows = [self.row('a', 'w1', 'd1'), self.row('b', 'w2', 'd2', 'validation'), self.row('c', 'w3', 'd3', 'test')]
            data.write_jsonl(source, rows)
            records = [dict(x=np.asarray([i, 1], np.float32), label=label, split=split,
                            group=split, field=f'{split}:{i}', status='visual')
                       for i, (label, split) in enumerate([('-', 'train'), ('0', 'train'), ('0', 'validation'), ('1', 'test')])]
            svm = Mock()
            svm.predict.side_effect = lambda x: (0, np.zeros((len(x), 1), np.float32))
            output = root / 'weights'
            with patch.object(sys, 'argv', ['train', '--dataset', str(source), '--output', str(output)]), \
                    patch.object(command, 'samples', return_value=iter(records)), \
                    patch.object(command.cv2.ml, 'SVM_create', return_value=svm), \
                    patch('sys.stdout', new_callable=io.StringIO):
                command.main()
            report = json.loads((output / 'model.json').read_text(encoding='utf-8'))
            self.assertEqual(report['class_ids'], {'-': 11, '0': 0})
            self.assertEqual(report['metrics']['test']['unknown_classes'], ['1'])
            self.assertEqual(report['metrics']['validation']['accuracy'], 1)
            self.assertEqual(report['metrics']['test']['accuracy'], 0)
            self.assertFalse(report['include_proposed'])
            self.assertEqual(sorted(svm.train.call_args.args[2].tolist()), [0, 11])

    def test_visual_audit_updates_drafts_without_overwriting_user_reviews(self):
        module_spec = importlib.util.spec_from_file_location('apply_handwriting_labels_command', directory / 'apply_handwriting_labels.py')
        command = importlib.util.module_from_spec(module_spec)
        with patch.dict(sys.modules, {'handwriting_data': data}):
            module_spec.loader.exec_module(command)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, manual, audit = [root / name for name in ('annotations.jsonl', 'labels.json', 'audit.json')]
            draft = self.row('draft', 'w', 'd')
            draft.update(pdf='scan.pdf', page=1, status='proposed', text='bad', kind='line')
            reviewed = self.row('user', 'w', 'd')
            reviewed.update(pdf='scan.pdf', page=1, status='reviewed', text='USER', kind='line')
            data.write_jsonl(source, [draft, reviewed])
            manual.write_text('{"pages":{}}', encoding='utf-8')
            audit.write_text(json.dumps({'scan.pdf': {'1': {'overrides': {'answer_01': '7'}}}}), encoding='utf-8')
            with patch.object(sys, 'argv', ['apply', '--dataset', str(source), '--labels', str(manual), '--audit', str(audit)]), \
                    patch('sys.stdout', new_callable=io.StringIO):
                command.main()
            first, second = data.read_jsonl(source)
            self.assertEqual((first['text'], first['status']), ('7', 'visual'))
            self.assertEqual((second['text'], second['status']), ('USER', 'reviewed'))


if __name__ == '__main__':
    unittest.main()
