"""Protocol edge cases: no neural model/download required."""
import unittest
from harq_protocol import run_feedback, text_crc, frame_schedule


class FeedbackTests(unittest.TestCase):
    def exercise(self, candidates, schedule=(1, 2, 4), erased=False):
        calls = []
        iterator = iter(candidates)
        def send(n):
            calls.append(n)
            return {'received_transmissions': 0 if erased else n,
                    'erased_transmissions': n if erased else 0,
                    'data_complex_channel_uses': 64 * n}
        def decode():
            return next(iterator)
        result = run_feedback(text_crc('مرحبا'), schedule, send, decode)
        return result, calls

    def test_crc_standard_vector_and_exact_wording(self):
        self.assertEqual(text_crc('123456789'), 0xcbf43926)
        self.assertNotEqual(text_crc('مرحبا'), text_crc('مرحبا '))
        self.assertNotEqual(text_crc('الاولى'), text_crc('الأولى'))

    def test_first_ack_does_not_send_future_frames(self):
        r, calls = self.exercise(['مرحبا'])
        self.assertEqual(calls, [1])
        self.assertEqual(r['retransmission_requests'], 0)
        self.assertEqual(r['feedback_bits'], 1)
        self.assertEqual(r['accepted_reconstruction'], 'مرحبا')

    def test_nack_then_ack(self):
        r, calls = self.exercise(['خطأ', 'مرحبا'])
        self.assertEqual(calls, [1, 2])
        self.assertEqual([t['feedback'] for t in r['trace']], ['NACK', 'ACK'])
        self.assertEqual(r['retransmission_requests'], 1)
        self.assertEqual(r['retransmitted_frames'], 2)
        self.assertEqual(r['physical_transmissions'], 3)

    def test_retry_limit_keeps_failed_candidate_unaccepted(self):
        r, calls = self.exercise(['خطأ'] * 3)
        self.assertEqual(calls, [1, 2, 4])
        self.assertEqual(r['status'], 'RETRY_LIMIT_REACHED')
        self.assertEqual(r['retransmission_requests'], 2)
        self.assertEqual(r['accepted_reconstruction'], '')
        self.assertEqual(r['reconstruction'], 'خطأ')
        self.assertFalse(r['trace'][-1]['retry_triggered'])

    def test_all_lost_never_decodes_but_charges_all_frames(self):
        r, calls = self.exercise([], erased=True)
        self.assertFalse(r['delivery_verified'])
        self.assertEqual(r['decoder_rounds'], 0)
        self.assertEqual(r['erased_transmissions'], 7)
        self.assertEqual(r['data_complex_channel_uses'], 448)
        self.assertEqual(r['feedback_bits'], 3)
        self.assertEqual(r['forward_control_bits'], 64)

    def test_budget_and_bad_configuration(self):
        for snr, total in [(-6, 100), (0, 26), (6, 7)]:
            self.assertEqual(sum(frame_schedule(snr)), total)
            self.assertEqual(len(frame_schedule(snr, 2)), 2)
        for snr, n in [(2, 3), (6, 0), (6, 4)]:
            with self.assertRaises(ValueError):
                frame_schedule(snr, n)
        with self.assertRaises(ValueError):
            run_feedback(0, [0], lambda _: None, lambda: '')


if __name__ == '__main__':
    unittest.main()
