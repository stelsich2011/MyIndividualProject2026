import unittest

import numpy as np

from oge_checker.replacements import preprocess_number, read_replacement_number, recognize_block


class _FakeEngine:
    def __init__(self, mapping):
        self.mapping = mapping

    def read(self, image):
        key = int(round(float(image.mean())))
        return self.mapping.get(key, ('', None))

    def read_formatted(self, image, spec):
        return self.read(image)


def _normalize(text):
    return ''.join(str(text).split())


class ReplacementNumberTests(unittest.TestCase):
    def test_preprocess_number_keeps_nearby_strokes_and_drops_far_speckles(self):
        image = np.full((60, 80), 255, dtype=np.uint8)
        # main body
        image[20:50, 50:70] = 0
        main_only, main_empty = preprocess_number(image)
        # a tiny detached stroke next to the digit must survive ...
        extended = image.copy()
        extended[30:32, 45:47] = 0
        # ... while a far speckle or printed grid dot must not widen the crop.
        extended[10:12, 10:12] = 0
        cleaned, empty = preprocess_number(extended)
        self.assertFalse(main_empty)
        self.assertFalse(empty)
        self.assertGreater(cleaned.shape[1], main_only.shape[1])
        self.assertLess(cleaned.shape[1], 60)

    def test_safe_preprocess_wins_ambiguous_5_vs_6(self):
        # safe image mean -> 250, fallback mean -> 100
        safe_img = np.full((56, 40), 250, dtype=np.uint8)
        fallback_img = np.full((56, 40), 100, dtype=np.uint8)
        engine = _FakeEngine({250: ('5', 0.94), 100: ('6', 0.94)})
        from oge_checker import replacements as mod
        old = mod.preprocess_number
        mod.preprocess_number = lambda image: (safe_img, False)
        try:
            number, confidence, status, candidates = read_replacement_number(
                engine, np.zeros((10, 10), dtype=np.uint8), _normalize,
                lambda image: (fallback_img, False), set(range(1, 13)))
        finally:
            mod.preprocess_number = old
        self.assertEqual(number, '5')
        self.assertEqual(status, 'ok')
        self.assertGreaterEqual(confidence, 0.9)
        self.assertTrue(any(c['number'] == '6' for c in candidates))

    def test_ambiguous_digits_without_clear_winner_go_to_review(self):
        safe_img = np.full((56, 40), 250, dtype=np.uint8)
        fallback_img = np.full((56, 40), 100, dtype=np.uint8)
        engine = _FakeEngine({250: ('5', 0.80), 100: ('6', 0.80)})
        from oge_checker import replacements as mod
        old = mod.preprocess_number
        mod.preprocess_number = lambda image: (safe_img, False)
        try:
            number, confidence, status, _ = read_replacement_number(
                engine, np.zeros((10, 10), dtype=np.uint8), _normalize,
                lambda image: (fallback_img, False), set(range(1, 13)))
        finally:
            mod.preprocess_number = old
        self.assertEqual(number, '')
        self.assertIsNone(confidence)
        self.assertEqual(status, 'ambiguous')

    def test_number_outside_variant_range_is_rejected(self):
        safe_img = np.full((56, 40), 250, dtype=np.uint8)
        engine = _FakeEngine({250: ('13', 0.99)})
        from oge_checker import replacements as mod
        old = mod.preprocess_number
        mod.preprocess_number = lambda image: (safe_img, False)
        try:
            number, confidence, status, _ = read_replacement_number(
                engine, np.zeros((10, 10), dtype=np.uint8), _normalize,
                lambda image: (np.full((56, 40), 100, dtype=np.uint8), False),
                set(range(1, 13)))
        finally:
            mod.preprocess_number = old
        self.assertEqual(status, 'invalid')
        self.assertEqual(number, '13')
        self.assertIsNone(confidence)


class RecognizeBlockTests(unittest.TestCase):
    def test_invalid_or_error_answer_does_not_override_main(self):
        image = np.full((120, 400), 255, dtype=np.uint8)
        # draw dark ink in first row left number and answer areas so cells are not empty
        image[10:40, 20:35] = 0   # number
        image[10:40, 60:120] = 0  # answer

        class Engine:
            def read(self, img):
                return ('', None)

            def read_formatted(self, img, spec):
                # number cell is narrow, answer is wide
                if img.shape[1] < 80:
                    return ('2', 0.99)
                return ('bad', 0.99)

        def fake_preprocess(img):
            return img, False

        def fake_preprocess_number(img):
            return img, False

        from oge_checker import replacements as mod
        old = mod.preprocess_number
        mod.preprocess_number = fake_preprocess_number
        try:
            changes, issues, entries = recognize_block(
                image, Engine(), fake_preprocess, _normalize,
                formats=lambda n: {'type': 'digits'},
                allowed_numbers={1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12})
        finally:
            mod.preprocess_number = old

        self.assertEqual(changes, {})
        self.assertTrue(entries)
        self.assertTrue(any('OCR не принят' in issue or 'формат' in issue.lower() for issue in issues))
        self.assertNotIn('2', changes)

    def test_ambiguous_number_does_not_apply_replacement(self):
        image = np.full((120, 400), 255, dtype=np.uint8)
        image[45:75, 20:35] = 0
        image[45:75, 60:120] = 0

        class Engine:
            def read_formatted(self, img, spec):
                if img.shape[1] < 80:
                    key = int(round(float(img.mean())))
                    return {250: ('5', 0.80), 100: ('6', 0.80)}.get(key, ('', None))
                return ('22112', 0.99)

        from oge_checker import replacements as mod
        old = mod.preprocess_number
        safe_img = np.full((56, 40), 250, dtype=np.uint8)
        fallback_img = np.full((56, 40), 100, dtype=np.uint8)
        mod.preprocess_number = lambda img: (safe_img, False)
        try:
            changes, issues, entries = recognize_block(
                image, Engine(), lambda img: (fallback_img, False), _normalize,
                formats=lambda n: {'type': 'digits'},
                allowed_numbers={1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12})
        finally:
            mod.preprocess_number = old

        self.assertEqual(changes, {})
        self.assertTrue(any('Неоднозначный номер замены' in issue for issue in issues))
        self.assertTrue(any(e.get('number_status') == 'ambiguous' for e in entries))

    def test_clear_number_and_answer_still_apply(self):
        image = np.full((120, 400), 255, dtype=np.uint8)
        image[10:40, 20:35] = 0
        image[10:40, 60:120] = 0

        class Engine:
            def read_formatted(self, img, spec):
                if img.shape[1] < 80:
                    return ('4', 0.99)
                return ('11', 0.99)

        from oge_checker import replacements as mod
        old = mod.preprocess_number
        mod.preprocess_number = lambda img: (img, False)
        try:
            changes, issues, entries = recognize_block(
                image, Engine(), lambda img: (img, False), _normalize,
                formats=lambda n: {'type': 'digits'},
                allowed_numbers={1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12})
        finally:
            mod.preprocess_number = old

        self.assertIn('4', changes)
        self.assertEqual(changes['4']['text'], '11')
        self.assertFalse(any('Неоднозначный' in issue for issue in issues))


if __name__ == '__main__':
    unittest.main()
