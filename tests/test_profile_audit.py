from copy import deepcopy
import unittest

from oge_checker.answer_formats import field_format, format_error
from oge_checker.constrained_ocr import alphabet
from oge_checker.subjects import catalog


def key_for(number, answer, spec=None):
    task = dict(accepted=[answer])
    if spec is not None:
        task['format'] = spec
    return dict(subject='informatics', default_variant='1', variants={'1': {str(number): task}})


class ProfileAuditTests(unittest.TestCase):
    def test_all_builtin_tasks_have_restricted_formats(self):
        for subject in catalog()['subjects'].values():
            for task in subject['tasks'].values():
                self.assertNotEqual(task['format']['type'], 'mixed')

    def test_informatics_sequences_and_words_choose_only_the_data_type(self):
        for n in (7, 11):
            for answer, expected in [('АБВГ', 'cyrillic'), ('DBAC', 'latin'), ('7312546', 'digits')]:
                spec = field_format(f'answer_{n:02}', key_for(n, answer))
                self.assertEqual(spec['type'], expected)
                self.assertFalse(format_error(answer, spec))
                self.assertTrue(format_error('@#', spec))
        self.assertEqual(field_format('answer_02', key_for(2, 'БАК'))['type'], 'cyrillic')
        self.assertEqual(field_format('answer_02', key_for(2, 'ABCA'))['type'], 'latin')
        self.assertTrue(format_error('A1B', dict(type='letters_or_digits')))
        self.assertTrue(format_error('1,2', dict(type='letters_or_digits')))
        self.assertFalse(format_error('ABC', dict(type='letters_or_digits')))
        self.assertFalse(format_error('123', dict(type='letters_or_digits')))
        self.assertIn('А', alphabet(dict(type='letters_or_digits')))
        self.assertIn('1', alphabet(dict(type='letters_or_digits')))

    def test_old_automatic_formats_are_updated_but_manual_overrides_survive(self):
        key = key_for(11, 'ВЫРИН', dict(type='mixed', manual=False))
        before = deepcopy(key)
        self.assertEqual(field_format('answer_11', key)['type'], 'cyrillic')
        self.assertEqual(key, before)
        key = key_for(7, 'АБВ', dict(type='digits', manual=False))
        self.assertEqual(field_format('answer_07', key)['type'], 'cyrillic')
        key['variants']['1']['7']['format']['manual'] = True
        self.assertEqual(field_format('answer_07', key)['type'], 'digits')

    def test_physics_choices_have_one_digit_and_measurements_keep_decimals(self):
        for number in (3, 5, 15):
            key = dict(subject='physics', default_variant='1', variants={'1': {str(number): dict(format=dict(type='decimal', max_length=0, manual=False))}})
            spec = field_format(f'answer_{number:02}', key)
            self.assertEqual(spec['type'], 'digits')
            self.assertEqual(spec['max_length'], 1)
            self.assertFalse(format_error('2', spec))
            self.assertTrue(format_error('2,5', spec))
            self.assertTrue(format_error('12', spec))
        for number in range(6, 12):
            spec = field_format(f'answer_{number:02}', dict(subject='physics'))
            self.assertFalse(format_error('-0,25', spec))

    def test_russian_words_preserve_hyphens_chemistry_answers_are_digits(self):
        for number in (8, 9, 12):
            spec = field_format(f'answer_{number:02}', dict(subject='russian'))
            self.assertFalse(format_error('всё-таки', spec))
            self.assertTrue(format_error('ABC', spec))
        for number in range(1, 20):
            spec = field_format(f'answer_{number:02}', dict(subject='chemistry'))
            self.assertFalse(format_error('123', spec))
            self.assertTrue(format_error('12.5', spec))
