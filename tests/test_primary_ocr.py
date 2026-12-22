import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from oge_checker.answers import field_value
from oge_checker.image_io import write_image
from oge_checker.recognize import recognize
from oge_checker.replacements import recognize_block


class TypedEngine:
    def __init__(self, values=None):
        self.types = []
        self.values = iter(values) if values is not None else None

    def read(self, image):
        raise AssertionError('Typed cells must never use unrestricted OCR')

    def read_formatted(self, image, spec):
        self.types.append(spec['type'])
        if self.values is not None:
            value = next(self.values)
        else:
            value = '007' if spec['type'] == 'digits' else 'ТЕКСТ'
        return value, .99 if value else None


class PrimaryOCRTests(unittest.TestCase):
    def run_field(self, name, engine, empty=False, alternate=False):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            image = np.full((40, 100, 3), 255, np.uint8)
            write_image(root / 'scan.png', image)
            manifest = dict(template='oge_math_form1_v1', pages=[dict(page=1, status='prepared', original='scan.png',
                fields={name: dict(image='scan.png'), 'replacements': dict(image='scan.png')})])
            if alternate:
                manifest['pages'][0]['fields'][name]['alternate_image'] = 'scan.png'
            (root / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
            key = dict(schema_version=1, demo=False, subject='russian', default_variant='1', variants={
                '1': {'8': dict(accepted=['СЛОВО'], points=1), '2': dict(accepted=['999'], points=1)}})
            with patch('oge_checker.recognize.preprocess', return_value=(image[:, :, 0], empty)), \
                    patch('oge_checker.recognize.recognize_replacements', return_value=({}, [], [])):
                data = recognize(root, root / 'out', engine=engine, answer_key=key)
            return data['pages'][0]['fields'][0]

    def test_first_pass_and_every_text_reread_are_typed(self):
        for name, expected in [('surname', 'cyrillic'), ('answer_08', 'cyrillic'), ('answer_02', 'digits')]:
            engine = TypedEngine()
            field = self.run_field(name, engine)
            self.assertTrue(engine.types)
            self.assertEqual(set(engine.types), {expected})
            self.assertEqual(field['candidate'], '007' if expected == 'digits' else 'ТЕКСТ')
            self.assertEqual(field['status'], 'recognized')
            self.assertEqual(field['format_policy'], 'primary_alphabet_v1')

    def test_nonempty_image_recovers_from_empty_first_decoding(self):
        field = self.run_field('answer_08', TypedEngine(['', 'СЛОВО', 'СЛОВО', '']))
        self.assertEqual(field['raw_text'], '')
        self.assertEqual(field['candidate'], 'СЛОВО')
        self.assertEqual(field['status'], 'recognized')

    def test_unreadable_name_recovers_from_agreed_grid_reads_without_replacing_raw(self):
        engine = TypedEngine(['', 'ИВАНОВ', 'ИВАНОВ', 'ИВАНОВ'])
        field = self.run_field('surname', engine, alternate=True)
        self.assertEqual(field['candidate'], 'ИВАНОВ')
        self.assertEqual(field['raw_text'], '')
        self.assertEqual(field['status'], 'recognized')
        self.assertEqual(field['adjustments'][0]['rule'], 'name_grid_consensus_v1')
        self.assertEqual(engine.types, ['cyrillic'] * 4)

    def test_grid_retry_preserves_recognized_names_and_skips_blank_fields(self):
        engine = TypedEngine(['ПЕТРОВ'])
        field = self.run_field('surname', engine, alternate=True)
        self.assertEqual(field['candidate'], 'ПЕТРОВ')
        self.assertEqual(len(engine.types), 1)
        blank_engine = TypedEngine([])
        blank = self.run_field('surname', blank_engine, empty=True, alternate=True)
        self.assertEqual(blank['status'], 'empty_candidate')
        self.assertFalse(blank_engine.types)

    def test_grid_name_retry_rejects_disagreement_low_scores_and_other_alphabets(self):
        from oge_checker.personal import retry_name_grid
        crop = np.full((50, 200), 255, np.uint8)
        preprocess = Mock(return_value=(crop, False))
        for readings in ([('ИВАНОВ', .89)], [('IVANOV', .99)],
                         [('ИВАНОВ', .99), ('ПЕТРОВ', .99), ('ИВАНОВ', .99)]):
            self.assertEqual(retry_name_grid(crop, Mock(side_effect=readings), preprocess), ('', None))

    def test_unreadable_cell_is_not_a_student_blank(self):
        field = self.run_field('answer_08', TypedEngine([''] * 4))
        self.assertEqual(field['candidate'], '')
        self.assertEqual(field['status'], 'ocr_error')
        self.assertIsNone(field_value(field))
        engine = TypedEngine()
        blank = self.run_field('answer_08', engine, empty=True)
        self.assertFalse(engine.types)
        self.assertEqual(blank['status'], 'empty_candidate')
        self.assertEqual(field_value(blank), '')

    def test_replacement_number_and_answer_use_separate_alphabets(self):
        engine = TypedEngine(['1', 'ТЕКСТ'])
        image = np.full((196, 1800, 3), 255, np.uint8)
        crop = np.full((40, 100), 255, np.uint8)
        # Only the first replacement cell contains ink; the rest are blank.
        number_preprocess = Mock(side_effect=[(crop, False)] * 6)
        preprocess = Mock(side_effect=[(crop, False)] + [(crop, True)] * 5)
        with patch('oge_checker.replacements.preprocess_number',
                   side_effect=[(crop, False)] + [(crop, True)] * 5):
            changes, _, _ = recognize_block(
                image, engine, preprocess, lambda x: x,
                formats=lambda _: dict(type='cyrillic'),
                number_preprocess=number_preprocess)
        self.assertEqual(engine.types, ['digits', 'cyrillic'])
        self.assertEqual(changes['1']['text'], 'ТЕКСТ')
