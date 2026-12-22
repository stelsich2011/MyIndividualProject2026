"""Run also in the Paddle training environment to verify actual gradients."""
import importlib.util
import os
from pathlib import Path
import unittest

import numpy as np

try:
    import paddle
except ImportError:
    paddle = None

spec = importlib.util.spec_from_file_location('neural_loss_training',
    Path(__file__).resolve().parents[1] / 'scripts/training/finetune_neural_recognizer.py')
training = importlib.util.module_from_spec(spec)
spec.loader.exec_module(training)


@unittest.skipIf(paddle is None, 'Paddle is installed in the separate training environment')
class NeuralLossTests(unittest.TestCase):
    def setUp(self):
        paddle.set_device(os.environ.get('OGE_CTC_TEST_DEVICE', 'cpu'))
        paddle.seed(123)

    def test_transposed_input_matches_explicitly_contiguous_ctc(self):
        batch = paddle.randn([3, 8, 5])
        logits = batch.transpose([1, 0, 2])
        sequences = [[1, 2], [2], [3]]
        function = paddle.nn.CTCLoss()
        actual = training.batch_loss(logits, sequences, function)
        expected = training.batch_loss(logits.contiguous(), sequences, function)
        self.assertAlmostEqual(float(actual), float(expected), places=5)

    def test_mixed_batch_matches_individual_losses_and_gradients(self):
        x = paddle.randn([8, 3, 5]); x.stop_gradient = False
        y = x.detach().clone(); y.stop_gradient = False
        sequences = [[1, 2], [], [3]]
        loss_fn = paddle.nn.CTCLoss(blank=0, reduction='mean')
        actual = training.batch_loss(x, sequences, loss_fn, .1)
        terms = []
        for i, sequence in enumerate(sequences):
            if sequence:
                terms.append(loss_fn(y[:, i:i+1, :], paddle.to_tensor([sequence], dtype='int32'),
                    paddle.to_tensor([8], dtype='int64', place=paddle.CPUPlace()),
                    paddle.to_tensor([len(sequence)], dtype='int64')))
            else:
                terms.append(-paddle.nn.functional.log_softmax(y[:, i:i+1, :], axis=-1)[:, :, 0].mean() * .1)
        expected = sum(terms) / 3
        actual.backward(); expected.backward()
        self.assertAlmostEqual(float(actual), float(expected), places=5)
        np.testing.assert_allclose(x.grad.numpy(), y.grad.numpy(), atol=1e-5)
        self.assertTrue(np.isfinite(x.grad.numpy()).all())

    def test_blank_weight_zero_has_no_blank_gradient(self):
        x = paddle.randn([8, 2, 5]); x.stop_gradient = False
        loss = training.batch_loss(x, [[1], []], paddle.nn.CTCLoss(), 0)
        loss.backward()
        self.assertTrue(np.isfinite(float(loss)))
        np.testing.assert_array_equal(x.grad.numpy()[:, 1, :], 0)
        self.assertGreater(float(paddle.abs(x.grad[:, 0, :]).sum()), 0)

    def test_all_blank_batch_has_finite_loss_and_gradient(self):
        x = paddle.randn([8, 2, 5]); x.stop_gradient = False
        loss = training.batch_loss(x, [[], []], paddle.nn.CTCLoss(), .1)
        loss.backward()
        expected = -paddle.nn.functional.log_softmax(x, axis=-1)[:, :, 0].mean() * .1
        self.assertAlmostEqual(float(loss), float(expected), places=5)
        self.assertTrue(np.isfinite(x.grad.numpy()).all())


if __name__ == '__main__':
    unittest.main()
