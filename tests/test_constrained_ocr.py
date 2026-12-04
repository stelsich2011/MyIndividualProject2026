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

    def test_alphabet_rejects_unsupported_letter_instead_of_deleting_it(self):
        decoder = CTCLabelDecode(character=['0', 'O', '1', 'А'])
        scores = np.array([[[.05, .02, .93, 0, 0, 0], [.02, .01, 0, .97, 0, 0]]])
        lines, _ = AlphabetDecoder(decoder, dict(type='digits'))(scores)
        self.assertEqual(lines[0], ('', 0.0))
        scores = np.array([[[.03, .01, .64, .01, .01, .30]]])
        self.assertEqual(AlphabetDecoder(decoder, dict(type='digits'))(scores)[0][0], ('', 0.0))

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
