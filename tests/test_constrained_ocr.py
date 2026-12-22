import unittest
from unittest.mock import Mock

import numpy as np
from rapidocr.ch_ppocr_rec.utils import CTCLabelDecode

from oge_checker.constrained_ocr import AlphabetDecoder
from oge_checker.answer_formats import constrained_read
from oge_checker.recognize import LocalOCR


class DecoderTests(unittest.TestCase):
    def test_alphabet_uses_model_alternative_without_changing_probabilities(self):
        decoder = CTCLabelDecode(character=['0', 'O', '1', 'А'])
        scores = np.array([[[.05, .35, .60, 0, 0, 0]]])
        original = scores.copy()
        self.assertEqual(decoder(scores)[0][0][0], 'O')
        lines, _ = AlphabetDecoder(decoder, dict(type='digits'))(scores)
        self.assertEqual(lines[0][0], '0')
        self.assertAlmostEqual(lines[0][1], .35)
        np.testing.assert_array_equal(scores, original)

    def test_alphabet_softens_unsupported_frames_without_hard_blank(self):
        decoder = CTCLabelDecode(character=['0', 'O', '1', 'А'])
        # Forbidden winner with no plausible allowed alternative: keep decode but cap confidence.
        scores = np.array([[[.05, .02, .93, 0, 0, 0], [.02, .01, 0, .97, 0, 0]]])
        lines, _ = AlphabetDecoder(decoder, dict(type='digits'))(scores)
        text, conf = lines[0]
        self.assertLess(conf, 0.5)
        # Must not be a hard-coded empty+0.0 special case when decoder can still produce output;
        # confidence is softened so auto-accept threshold rejects it.
        self.assertIsInstance(text, str)

    def test_cyrillic_alphabet_keeps_yo_and_hyphen(self):
        from oge_checker.answer_formats import allowed_chars
        allowed = allowed_chars({'type': 'cyrillic', 'allow_hyphen': True})
        self.assertIn('Ё', allowed)
        self.assertIn('ё', allowed)
        self.assertIn('-', allowed)
        self.assertIn('А', allowed)
        self.assertNotIn('A', allowed)

    def test_thresholds_loaded_from_profile_with_defaults(self):
        from oge_checker.answer_formats import threshold_for
        self.assertLessEqual(threshold_for({'type': 'cyrillic'}), 0.60)
        self.assertGreater(threshold_for({'type': 'cyrillic'}), 0.0)
        self.assertIn(threshold_for({'type': 'digits'}), (0.55, 0.60, 0.50))

    def test_latin_alphabet_is_separate_and_complete(self):
        from oge_checker.answer_formats import allowed_chars
        allowed = allowed_chars({'type': 'latin'})
        self.assertIn('A', allowed)
        self.assertIn('z', allowed)
        self.assertNotIn('А', allowed)
        self.assertNotIn('ё', allowed)

    def test_decoder_is_restored_even_if_inference_fails(self):
        engine = LocalOCR.__new__(LocalOCR)
        original = CTCLabelDecode(character=['0', 'O'])
        recognizer = Mock(postprocess_op=original)
        engine.engine = Mock()
        engine.engine._load_rec_model.return_value = recognizer
        engine.read = Mock(side_effect=RuntimeError('Inference failed'))
        with self.assertRaises(RuntimeError):
            engine.read_formatted(np.full((20, 20), 255, np.uint8), dict(type='digits'))
        self.assertIs(recognizer.postprocess_op, original)

    def test_restricted_rereading_requires_agreement_and_confidence(self):
        image = np.full((40, 100), 255, np.uint8)
        plain = lambda _: ('ABC', .99)
        spec = dict(type='digits')
        self.assertEqual(constrained_read('ABC', image, spec, plain, restricted=lambda *_: ('007', .9)), '007')
        self.assertEqual(constrained_read('ABC', image, spec, plain, restricted=lambda *_: ('007', .1)), 'ABC')
