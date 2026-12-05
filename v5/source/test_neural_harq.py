"""Coupled physical channel: round boundaries must not alter observations."""
import unittest
import torch
from neural_harq import ObservationAccumulator
from erasure_receiver import observe_with_packet_loss


class ChannelTests(unittest.TestCase):
    def test_partitioned_rounds_match_single_burst(self):
        torch.manual_seed(18)
        z = torch.randn(1, 5, 128)
        attention = torch.tensor([[1, 1, 1, 0, 0]])
        scores = torch.ones(64)
        for loss in [0., .3, 1.]:
            a = ObservationAccumulator(z, attention, scores, 6, 44, loss)
            costs = [a.send(n) for n in (1, 2, 4)]
            b = ObservationAccumulator(z, attention, scores, 6, 44, loss)
            total = b.send(7)
            self.assertTrue(torch.equal(a.numerator, b.numerator))
            self.assertTrue(torch.equal(a.precision, b.precision))
            self.assertEqual(a.frames, b.frames)
            for key in total:
                self.assertEqual(sum(c[key] for c in costs), total[key])
            num, p, old = observe_with_packet_loss(z, attention, 6,
                torch.Generator().manual_seed(44), rounds=7, scores=scores, packet_loss=loss)
            self.assertTrue(torch.allclose(a.numerator, num, rtol=2e-6, atol=2e-6))
            self.assertTrue(torch.allclose(a.precision, p, rtol=2e-6, atol=2e-6))
            self.assertEqual(total['data_complex_channel_uses'], 3 * 64 * 7)
            self.assertEqual(total['erased_transmissions'], int(old['erased_transmissions'][0]))
            self.assertTrue(torch.isfinite(a.numerator).all())
            if loss == 1.:
                self.assertEqual(float(a.numerator.abs().sum()), 0.)
                self.assertEqual(float(a.precision.sum()), 0.)


if __name__ == '__main__':
    unittest.main()
