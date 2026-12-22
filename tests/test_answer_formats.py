import unittest
import numpy as np
import cv2

from oge_checker.answer_formats import field_format, format_error


class AnswerFormatTests(unittest.TestCase):
    def test_letters_or_digits_allows_digits_and_letters(self):
        spec = {'type': 'letters_or_digits'}
        self.assertEqual(format_error('14', spec), '')
        self.assertEqual(format_error('СЛОВО', spec), '')
        self.assertEqual(format_error('ABC', spec), '')

    def test_manual_format_stays_strict(self):
        key = {
            'subject': 'russian', 'default_variant': '1',
            'variants': {'1': {'12': {'format': {'type': 'cyrillic', 'manual': True}}}}
        }
        spec = field_format('answer_12', key=key, variant='1')
        self.assertEqual(spec['type'], 'cyrillic')
        self.assertNotEqual(format_error('14', spec), '')

    def test_fio_preprocess_conservative_mode_removes_small_speckles(self):
        from oge_checker.recognize import preprocess
        image = np.full((64, 300), 255, dtype=np.uint8)
        # Isolated small speckle should be removed in conservative FIO mode.
        cv2.rectangle(image, (10, 10), (12, 12), 0, -1)
        # Main stroke should remain.
        cv2.rectangle(image, (40, 25), (65, 28), 0, -1)
        cleaned_fio, empty = preprocess(image, preserve_small_marks=False)
        self.assertFalse(empty)
        components, _, stats, _ = cv2.connectedComponentsWithStats(255 - cleaned_fio)
        # only main stroke remains
        self.assertEqual(components - 1, 1)

    def test_subject_context_masks_keep_numeric_answers_strict(self):
        math_spec = field_format('answer_01', key={'subject': 'math'}, variant='1')
        rus_spec = field_format('answer_08', key={'subject': 'russian'}, variant='1')
        self.assertEqual(math_spec['type'], 'decimal')
        self.assertEqual(rus_spec['type'], 'cyrillic')
        self.assertNotEqual(format_error('12А', math_spec), '')
        self.assertEqual(format_error('-0,5', math_spec), '')
        self.assertEqual(format_error('3.14', math_spec), '')
        self.assertNotEqual(format_error('3,1,4', math_spec), '')
        self.assertNotEqual(format_error('ABC', rus_spec), '')
