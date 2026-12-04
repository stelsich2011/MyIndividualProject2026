import unittest
from unittest.mock import Mock
import numpy as np
from oge_checker.recognize import recover_transcription
from oge_checker.answers import field_value


class TranscriptionTests(unittest.TestCase):
    def test_recovery_is_visible_and_cannot_change_grading(self):
        field = dict(candidate='', status='format_error', warnings=[], corrected_text=None,
                     format_spec={'type': 'digits'})
        engine = Mock(); engine.read.return_value = ('ABC', .99)
        recover_transcription(field, np.zeros((48, 80), np.uint8), False, engine)
        self.assertEqual(field['transcription'], 'ABC')
        self.assertEqual(field['candidate'], '')
        self.assertIsNone(field_value(field))
        self.assertTrue(field['transcription_requires_review'])
        field['corrected_text'] = '007'
        self.assertEqual(field_value(field), '007')

    def test_blank_and_accepted_fields_do_not_trigger_extra_inference(self):
        engine = Mock()
        for candidate, blank in [('', True), ('007', False)]:
            field = dict(candidate=candidate, warnings=[])
            recover_transcription(field, None, blank, engine)
            self.assertNotIn('transcription', field)
        engine.read.assert_not_called()

    def test_failed_fallback_preserves_candidate_and_reports_failure(self):
        engine = Mock(); engine.read.side_effect = RuntimeError('unavailable')
        field = dict(candidate='', warnings=[])
        recover_transcription(field, None, False, engine)
        self.assertEqual(field['candidate'], '')
        self.assertNotIn('transcription', field)
        self.assertTrue(field['warnings'])

    def test_feature_can_be_disabled_and_stale_reading_is_removed(self):
        engine = Mock(); engine.recover_for_review = False
        field = dict(candidate='', warnings=[], transcription='OLD', transcription_requires_review=True)
        recover_transcription(field, None, False, engine)
        self.assertNotIn('transcription', field)
        self.assertNotIn('transcription_requires_review', field)
        engine.read.assert_not_called()
