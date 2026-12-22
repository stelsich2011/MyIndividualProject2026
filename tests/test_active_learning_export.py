import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts' / 'training'))


class ActiveLearningExportTests(unittest.TestCase):
    def _write_image(self, path, value=255):
        path.parent.mkdir(parents=True, exist_ok=True)
        image = np.full((32, 96), value, dtype=np.uint8)
        if value < 255:
            cv2.rectangle(image, (10, 10), (40, 22), 0, -1)
        cv2.imwrite(str(path), image)

    def test_collect_candidates_selects_requested_cases(self):
        from export_active_learning import collect_candidates

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'recognition'
            root.mkdir()
            # cleaned crops
            self._write_image(root / 'page_001' / 'answer_01.png', value=255)
            self._write_image(root / 'page_001' / 'answer_02.png', value=255)
            self._write_image(root / 'page_001' / 'answer_03.png', value=255)
            self._write_image(root / 'page_001' / 'class.png', value=255)
            self._write_image(root / 'page_001' / 'answer_04.png', value=255)
            # original with ink for blank-with-ink case
            self._write_image(root / 'page_001' / 'answer_04_original.png', value=255)
            ink = np.full((32, 96), 255, dtype=np.uint8)
            cv2.rectangle(ink, (8, 8), (30, 24), 0, -1)
            cv2.imwrite(str(root / 'page_001' / 'answer_04_original.png'), ink)

            recognition = {
                'pages': [{
                    'page': 1,
                    'fields': [
                        {
                            'id': '1:answer_01', 'name': 'answer_01', 'candidate': '12',
                            'raw_text': '12', 'confidence': 0.50, 'status': 'recognized',
                            'format_spec': {'type': 'decimal'},
                            'cleaned': 'page_001/answer_01.png', 'original': 'page_001/answer_01.png',
                            'warnings': [], 'adjustments': [],
                        },
                        {
                            'id': '1:answer_02', 'name': 'answer_02', 'candidate': '13',
                            'raw_text': '18', 'confidence': 0.92, 'status': 'recognized',
                            'format_spec': {'type': 'decimal'},
                            'numeric_result': {'candidate': '13', 'agreements': [0.9, 0.9], 'distances': [0.1, 0.1]},
                            'cleaned': 'page_001/answer_02.png', 'original': 'page_001/answer_02.png',
                            'warnings': ['Модели OCR расходятся'], 'adjustments': [{'rule': 'cell_classifier_v1'}],
                        },
                        {
                            'id': '1:class', 'name': 'class', 'candidate': '9А',
                            'raw_text': '9А', 'confidence': 0.91, 'status': 'recognized',
                            'format_spec': {'type': 'cyrillic_digits'},
                            'cleaned': 'page_001/class.png', 'original': 'page_001/class.png',
                            'warnings': ['Имя уточнено по словарю и похожим буквам; исходное OCR сохранено'],
                            'adjustments': [{'rule': 'personal_context_v1', 'before': '9Л', 'after': '9А'}],
                        },
                        {
                            'id': '1:answer_03', 'name': 'answer_03', 'candidate': '42',
                            'raw_text': '42', 'confidence': 0.99, 'status': 'recognized',
                            'format_spec': {'type': 'decimal'},
                            'cleaned': 'page_001/answer_03.png', 'original': 'page_001/answer_03.png',
                            'warnings': [], 'adjustments': [],
                        },
                        {
                            'id': '1:answer_04', 'name': 'answer_04', 'candidate': '',
                            'raw_text': '', 'confidence': None, 'status': 'empty_candidate',
                            'format_spec': {'type': 'decimal'},
                            'cleaned': 'page_001/answer_04.png', 'original': 'page_001/answer_04_original.png',
                            'warnings': [], 'adjustments': [],
                        },
                    ],
                }]
            }
            out = Path(tmp) / 'active'
            out.mkdir()
            candidates, stats = collect_candidates(root / 'recognition.json', recognition, out)

            by_id = {row['id']: row for row in candidates}
            self.assertEqual(stats['selected'], 4)
            self.assertNotIn('1:answer_03', by_id)

            low = by_id['1:answer_01']
            self.assertIn('low_confidence<0.55', low['reason'])
            self.assertEqual(low['status'], 'UNVERIFIED')
            self.assertEqual(low['field_name'], 'answer_01')
            self.assertEqual(low['predicted_text'], '12')

            disagree = by_id['1:answer_02']
            self.assertTrue({'neural_numeric_disagreement', 'numeric_correction'} & set(disagree['reason']))

            personal = by_id['1:class']
            self.assertIn('personal_correction', personal['reason'])

            blank = by_id['1:answer_04']
            self.assertIn('blank_with_ink', blank['reason'])

            # compatibility fields for quick review -> annotations.jsonl
            for row in candidates:
                for key in ('id', 'field_name', 'predicted_text', 'confidence', 'reason', 'status',
                            'field', 'text', 'kind', 'split', 'group', 'page_id', 'image'):
                    self.assertIn(key, row)
                self.assertEqual(row['status'], 'UNVERIFIED')
                self.assertTrue((out / row['image']).is_file())


if __name__ == '__main__':
    unittest.main()
