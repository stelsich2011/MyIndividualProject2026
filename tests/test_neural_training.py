from collections import Counter
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts' / 'training'))


class AugmentationTests(unittest.TestCase):
    def setUp(self):
        try:
            import cv2  # noqa: F401
        except Exception as exc:
            self.skipTest(f'cv2 not installed: {exc}')

    def test_augment_canvas_shape_dtype_range_and_white_bg(self):
        from finetune_neural_recognizer import augment_canvas

        canvas = np.full((48, 320), 255, dtype=np.uint8)
        canvas[20:28, 40:120] = 30
        rng = np.random.default_rng(123)
        out = augment_canvas(canvas, rng, 'medium')
        self.assertEqual(out.shape, (48, 320))
        self.assertEqual(out.dtype, np.uint8)
        self.assertGreaterEqual(int(out.min()), 0)
        self.assertLessEqual(int(out.max()), 255)
        self.assertEqual(int(out[0, 0]), 255)
        self.assertEqual(int(out[-1, -1]), 255)

    def test_augment_canvas_reproducible_by_seed(self):
        from finetune_neural_recognizer import augment_canvas
        canvas = np.full((48, 320), 255, dtype=np.uint8)
        canvas[18:30, 60:140] = 20
        a = augment_canvas(canvas, np.random.default_rng(42), 'light')
        b = augment_canvas(canvas, np.random.default_rng(42), 'light')
        c = augment_canvas(canvas, np.random.default_rng(43), 'light')
        self.assertTrue(np.array_equal(a, b))
        self.assertFalse(np.array_equal(a, c))

    def test_augment_off_returns_same(self):
        from finetune_neural_recognizer import augment_canvas
        canvas = np.full((48, 320), 255, dtype=np.uint8)
        canvas[10:20, 10:30] = 0
        out = augment_canvas(canvas, np.random.default_rng(1), 'off')
        self.assertTrue(np.array_equal(out, canvas))


class FreezeStageTests(unittest.TestCase):
    def setUp(self):
        try:
            import paddle  # noqa: F401
        except Exception as exc:
            self.skipTest(f'paddle not installed: {exc}')

    def _build(self):
        from pathlib import Path
        import paddle
        paddle.set_device('cpu')
        root = Path(__file__).resolve().parents[1]
        paddleocr = root / 'build' / 'PaddleOCR'
        if not paddleocr.exists():
            self.skipTest('build/PaddleOCR not available')
        sys.path.insert(0, str(paddleocr))
        from finetune_neural_recognizer import build_recognizer
        model = build_recognizer(paddleocr, 200)
        return model

    def test_head_only_freezes_backbone_and_encoder(self):
        from finetune_neural_recognizer import apply_train_stage
        model = self._build()
        apply_train_stage(model, 'head-only')
        self.assertTrue(all(p.stop_gradient for p in model.backbone.parameters()))
        self.assertTrue(all(p.stop_gradient for p in model.head.ctc_encoder.parameters()))
        self.assertTrue(any(not p.stop_gradient for p in model.head.ctc_head.parameters()))

    def test_partial_unfreezes_encoder_and_top_backbone(self):
        from finetune_neural_recognizer import apply_train_stage
        model = self._build()
        apply_train_stage(model, 'partial')
        self.assertTrue(any(not p.stop_gradient for p in model.head.ctc_head.parameters()))
        self.assertTrue(any(not p.stop_gradient for p in model.head.ctc_encoder.parameters()))
        backbone_flags = [p.stop_gradient for p in model.backbone.parameters()]
        self.assertTrue(any(backbone_flags))
        self.assertTrue(any(not f for f in backbone_flags))

    def test_freeze_batch_norm_sets_eval_and_freezes_affine(self):
        import paddle
        from finetune_neural_recognizer import apply_train_stage, freeze_batch_norm_layers
        model = self._build()
        apply_train_stage(model, 'full')
        freeze_batch_norm_layers(model)
        for layer in model.sublayers():
            if isinstance(layer, (paddle.nn.BatchNorm, paddle.nn.BatchNorm2D, paddle.nn.BatchNorm1D)):
                self.assertFalse(layer.training)
                if getattr(layer, 'weight', None) is not None:
                    self.assertTrue(layer.weight.stop_gradient)
                if getattr(layer, 'bias', None) is not None:
                    self.assertTrue(layer.bias.stop_gradient)


class SyntheticDataTests(unittest.TestCase):
    def setUp(self):
        try:
            import cv2  # noqa: F401
            import PIL  # noqa: F401
        except Exception as exc:
            self.skipTest(f'image dependencies not installed: {exc}')

    def test_make_sample_is_canvas_compatible_and_deterministic(self):
        import random

        import numpy as np
        from generate_synthetic_oge import make_sample

        a = make_sample(random.Random(11), np.random.default_rng(11), [])
        b = make_sample(random.Random(11), np.random.default_rng(11), [])
        canvas, text, kind, font = a
        self.assertEqual(canvas.shape, (3, 48, 320))
        self.assertEqual(canvas.dtype, np.uint8)
        self.assertTrue(text)
        self.assertIn(kind, {'surname', 'first_name', 'patronymic',
                             'answer_numeric', 'answer_text', 'class'})
        self.assertIsNone(font)
        self.assertTrue(np.array_equal(canvas, b[0]))
        self.assertEqual(text, b[1])

    def test_cli_dataset_is_finetune_compatible_and_train_only(self):
        script = ROOT / 'scripts' / 'training' / 'generate_synthetic_oge.py'
        dictionary = ROOT / 'build' / 'PaddleOCR' / 'ppocr' / 'utils' / 'dict' / 'ppocrv5_cyrillic_dict.txt'
        if not dictionary.exists():
            self.skipTest('pretrained dictionary not available')
        encoding = set([''] + dictionary.read_text(encoding='utf-8').splitlines() + [' '])
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'synthetic'
            result = subprocess.run([sys.executable, '-X', 'utf8', str(script),
                                     '--output', str(output), '--num-samples', '200',
                                     '--seed', '17', '--fonts-limit', '4'],
                                    capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 0, result.stderr)
            rows = json.loads((output / 'labels.json').read_text(encoding='utf-8'))
            images = np.load(output / 'images.npz')['images']
            dataset = json.loads((output / 'dataset.json').read_text(encoding='utf-8'))
            meta = json.loads((output / 'meta.json').read_text(encoding='utf-8'))
            self.assertEqual(len(rows), 200)
            self.assertEqual(images.shape, (200, 3, 48, 320))
            self.assertEqual(images.dtype, np.uint8)
            self.assertTrue(all(row['split'] == 'train' and row['status'] == 'synthetic' for row in rows))
            self.assertEqual(dataset['splits'], {'train': 200, 'validation': 0, 'test': 0})
            self.assertTrue(dataset['synthetic'])
            self.assertEqual(meta['fields'], dict(Counter(row['field'] for row in rows)))
            unsupported = {char for row in rows for char in row['text'] if char not in encoding}
            self.assertFalse(unsupported, unsupported)
            snapshot = (output / 'annotations_snapshot.jsonl').read_bytes()
            self.assertEqual(dataset['dataset_sha256'], hashlib.sha256(snapshot).hexdigest())
            fields = {row['field'] for row in rows}
            self.assertTrue({'surname', 'first_name', 'patronymic'} & fields)
            self.assertIn('answer_numeric', fields)
            self.assertIn('answer_text', fields)
            self.assertIn('class', fields)

    def test_validate_dataset_allows_synthetic_train_only(self):
        from finetune_neural_recognizer import validate_dataset

        encoding = {'A', '1'}
        rows = [
            dict(id='real', field='answer_numeric', text='A1', split='train', group='train', status='visual'),
            dict(id='synth', field='answer_numeric', text='A1', split='train', group='synthetic', status='synthetic'),
        ]
        validate_dataset(rows, 2, encoding)
        rows[1]['split'] = 'validation'
        with self.assertRaisesRegex(ValueError, 'Synthetic rows must be in train split'):
            validate_dataset(rows, 2, encoding)


if __name__ == '__main__':
    unittest.main()
