"""Frozen neural receiver with CRC feedback and cumulative soft combining.

This is whole-feature-copy Chase-style HARQ, not the paper's learned
FDE/FIR selective-feature protocol. Original V3.1 inference is unchanged.
"""
import torch
from transformers.modeling_outputs import BaseModelOutput
from receiver import Receiver, posterior
from erasure_receiver import observe_with_packet_loss
from harq_protocol import text_crc, frame_schedule, run_feedback


class ObservationAccumulator:
    """Physical channel. It has no original text or reference-quality metric."""
    def __init__(self, z, attention, scores, snr_db, seed, packet_loss):
        if z.shape[0] != 1:
            raise ValueError('Interactive HARQ currently supports one sentence at a time.')
        if not 0 <= packet_loss <= 1:
            raise ValueError('Packet loss must be between 0 and 1.')
        self.z, self.attention, self.scores = z, attention, scores
        self.snr_db, self.packet_loss = snr_db, packet_loss
        self.generator = torch.Generator(device=z.device).manual_seed(seed)
        self.numerator = torch.zeros_like(z)
        self.precision = torch.zeros_like(z)
        self.frames = []

    def send(self, count):
        received = erased = symbols = 0
        for _ in range(count):
            num, precision, cost = observe_with_packet_loss(
                self.z, self.attention, self.snr_db, self.generator,
                rounds=1, scores=self.scores, packet_loss=self.packet_loss)
            self.numerator += num
            self.precision += precision
            live, lost = int(cost['received_transmissions'][0]), int(cost['erased_transmissions'][0])
            received += live
            erased += lost
            symbols += int(cost['data_complex_channel_uses'][0])
            self.frames.append({'copy': len(self.frames) + 1, 'erased': [bool(lost)]})
        return {'received_transmissions': received, 'erased_transmissions': erased,
                'data_complex_channel_uses': symbols}


class NeuralHarqSession:
    def __init__(self, model, state):
        self.model = model
        self.mean, self.variance, self.scores = [state[k].to(model.device)
                                                for k in ('mean', 'variance', 'scores')]
        self.receiver = Receiver(self.mean, self.variance).to(model.device)
        self.receiver.load_state_dict(state['receiver'])
        self.receiver.eval().requires_grad_(False)

    @torch.inference_mode()
    def prepare(self, text):
        # Transmitter only. No truncation: model.batch rejects >96 tokens.
        tokens, attention = self.model.batch([text])
        return self.model.encode(tokens, attention), attention, text_crc(text)

    @torch.inference_mode()
    def receive(self, z, attention, expected_crc, snr_db, seed=44,
                packet_loss=0., max_rounds=3, fixed_control=False):
        # Receiver does not take the source text. z is held by the simulated
        # physical transmitter; decode sees only noisy sufficient statistics.
        schedule = frame_schedule(snr_db, max_rounds)
        if fixed_control:
            schedule = (sum(schedule),)
        channel = ObservationAccumulator(z, attention, self.scores, snr_db, seed, packet_loss)

        def decode():
            q = posterior(channel.numerator, channel.precision, self.mean, self.variance)
            latent = self.receiver(q, channel.precision, attention)
            restored = self.model.codec.decode(latent, torch.ones_like(latent), attention)
            ids = self.model.language.generate(
                encoder_outputs=BaseModelOutput(last_hidden_state=restored),
                attention_mask=attention, max_new_tokens=self.model.max_tokens + 16,
                num_beams=1, do_sample=False, use_cache=True)
            return self.model.tokenizer.decode(ids[0], skip_special_tokens=True)

        result = run_feedback(expected_crc, schedule, channel.send, decode)
        result.update(
            method='neural_fixed_crc_control' if fixed_control else 'neural_crc_harq',
            packet_loss_probability=packet_loss, frame_trace=channel.frames,
            physical_repetitions=result['physical_transmissions'],
            note='CRC checks exact UTF-8 wording. Failed candidates are not accepted. '
                 'Whole-feature-copy HARQ; no learned FDE/FIR selection. '
                 'Reliable 32-bit CRC and 32-bit scale header, reliable feedback and perfect CSI assumed.')
        return result
