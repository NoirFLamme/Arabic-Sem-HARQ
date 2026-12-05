"""Arabic V5 paired experiment with receiver-side, per-round repair ranking."""

import math
import time

import torch
from transformers.modeling_outputs import BaseModelOutput

from compact_feedback import pack_request, unpack_request
from entropy_channel import EntropyChannel
from entropy_gate import predictive_entropy, stop_decision
from entropy_harq import EntropyHarqSession
from harq_protocol import frame_schedule
from receiver import posterior
from selective_channel import sender_selection, stable_top_mask


def select_repairs(risk, eligible, importance, limit, sensitivity=None):
    scores = risk + importance * 1e-6
    if sensitivity is not None:
        # Keep V5's risk/FIR order as the secondary key for equal products.
        shape = eligible.shape
        baseline_order = scores.flatten(1).argsort(descending=True, stable=True)
        priority = (risk * sensitivity).flatten(1).gather(1, baseline_order)
        priority = priority.masked_fill(~eligible.flatten(1).gather(1, baseline_order), -torch.inf)
        ranked = baseline_order.gather(1, priority.argsort(descending=True, stable=True))
        chosen = torch.zeros_like(eligible.flatten(1))
        slots = torch.arange(ranked.shape[-1], device=risk.device)[None, :] < limit[:, None]
        return (chosen.scatter_(1, ranked, slots) & eligible.flatten(1)).reshape(shape)
    return stable_top_mask(scores, eligible, limit)


def choose_next(risk, sent, valid, importance, capacity, repair_limit, threshold, sensitivity=None):
    eligible = sent & valid & (risk >= threshold)
    repairs = select_repairs(risk, eligible, importance, repair_limit, sensitivity)
    selected = sender_selection(repairs, sent, valid, importance, capacity)
    return selected, repairs, int(eligible.sum())


class DynamicFirSession(EntropyHarqSession):
    def receiver_sensitivity(self, recovered, attention, candidate_ids):
        """One backward pass to recovered latents, with the generated prefix fixed."""
        with torch.enable_grad():
            latent = recovered.detach().clone().requires_grad_(True)
            attention = attention.clone()
            candidate_ids = candidate_ids.clone()
            hidden = self.model.codec.decode(latent, torch.ones_like(latent), attention)
            output = self.model.language(
                encoder_outputs=BaseModelOutput(last_hidden_state=hidden),
                attention_mask=attention,
                decoder_input_ids=candidate_ids[:, :-1],
                use_cache=False,
            )
            targets = candidate_ids[:, 1:]
            keep = targets.ne(self.model.tokenizer.pad_token_id)
            probabilities = output.logits.float().softmax(-1)
            predicted = probabilities.gather(-1, targets[..., None]).squeeze(-1)
            score = (predicted * keep).sum() / keep.sum().clamp_min(1)
            gradient, = torch.autograd.grad(score, latent)
            return gradient.float().unflatten(-1, (-1, 2)).norm(dim=-1)

    @torch.no_grad()
    def receive_trial(self, z, attention, snr, seed, loss, repair_fraction, policy,
                      max_rounds=3, ack_check=None):
        """One sentence. Both arms disable optional repeats and share the copy schedule."""
        if z.shape[0] != 1 or policy not in ('fde', 'fde_dynamic_fir'):
            raise ValueError('Expected one sentence and a supported policy')
        if not 0 < repair_fraction <= 1:
            raise ValueError('Repair fraction must be in (0, 1]')
        channel = EntropyChannel(z, attention, snr, [seed], loss)
        schedule = frame_schedule(snr, max_rounds)
        valid = channel.valid
        importance = self.importance[None, None, :].expand_as(valid)
        sent = torch.zeros_like(valid)
        request = torch.zeros_like(valid)
        valid_count = valid.flatten(1).sum(-1)
        capacity = (valid_count * self.capacity_fraction).ceil().long()
        repair_limit = (valid_count * repair_fraction).floor().long().clamp_min(1)
        repair_limit = torch.minimum(repair_limit, capacity)
        first_capacity = (valid_count * self.initial_fraction).ceil().long()
        candidate_ids = None
        candidate = ''
        uncertainty = torch.full((1,), math.log(self.vocabulary_size),
                                 device=z.device, dtype=torch.float64)
        receiver_signals = (0., 0., 0.)
        received_total = 0
        trace = []
        status = 'NACK_LIMIT_REACHED'

        for index, copies in enumerate(schedule):
            if index == 0:
                chosen = stable_top_mask(importance, valid, first_capacity)
            else:
                chosen = sender_selection(request, sent, valid, importance, capacity)
            repeated = int((chosen & sent).sum())
            part, = channel.send(chosen, copies)
            sent |= chosen
            received_total += part['received_transmissions']

            numerator, precision = channel.statistics()
            q = posterior(numerator, precision, self.mean, self.variance)
            recovered = self.receiver(q, precision, attention)
            risk = self.fde(recovered, q, precision, self.mean, self.variance)
            no_observation = precision.unflatten(-1, (-1, 2)).sum(-1).eq(0)
            risk = risk.masked_fill(no_observation & sent, 1.)
            if part['received_transmissions']:
                hidden = self.model.codec.decode(recovered, torch.ones_like(recovered), attention)
                generated = self.model.language.generate(
                    encoder_outputs=BaseModelOutput(last_hidden_state=hidden),
                    attention_mask=attention, max_new_tokens=self.model.max_tokens + 16,
                    num_beams=1, do_sample=False, use_cache=True,
                    return_dict_in_generate=True, output_logits=True,
                )
                candidate_ids = generated.sequences
                previous_candidate = candidate
                candidate = self.model.tokenizer.decode(candidate_ids[0], skip_special_tokens=True)
                uncertainty, _, _ = predictive_entropy(
                    candidate_ids, generated.logits, self.model.tokenizer.pad_token_id,
                    self.model.tokenizer.eos_token_id,
                )
                if ack_check is not None:
                    from ack_features import decoder_features
                    receiver_signals = decoder_features(
                        candidate_ids, generated.logits, self.model.tokenizer, previous_candidate,
                        candidate,
                    )
                del generated

            gamma = channel.snr_mean if self.gate_config.snr_mode == 'per_symbol' else channel.snr_sum
            eligible = torch.tensor([received_total > 0 and bool(candidate.strip())], device=z.device)
            passed, threshold, _ = stop_decision(
                gamma, uncertainty, self.vocabulary_size, eligible, self.gate_config
            )
            baseline_ack = bool(passed[0])
            ack = baseline_ack
            check_trace = {}
            if ack_check is not None:
                learned_features = [
                    float(gamma[0]), float(uncertainty[0]), *receiver_signals,
                    float(risk[sent].mean()),
                    float((valid & ~no_observation).sum() / valid.sum()), float(index + 1),
                ]
                erased = [frame['erased'] for frame in part['frames']]
                ack, check_trace = ack_check(baseline_ack, candidate, learned_features, erased)
                check_trace.update(baseline_ack=baseline_ack, receiver_features=learned_features,
                                   erased=erased)
            may_retry = not ack and index + 1 < len(schedule)
            eligible_repairs = 0
            changed_repairs = 0
            gradient_ms = 0.
            gradient_status = 'not_needed'
            payload = ''
            retry = False
            if may_retry:
                next_packet, repairs, eligible_repairs = choose_next(
                    risk, sent, valid, importance, capacity, repair_limit, self.risk_threshold
                )
                if policy == 'fde_dynamic_fir' and eligible_repairs > int(repair_limit[0]):
                    if candidate_ids is None or not candidate.strip():
                        gradient_status = 'no_candidate'
                    else:
                        if z.is_cuda:
                            torch.cuda.synchronize(z.device)
                        started = time.perf_counter()
                        sensitivity = self.receiver_sensitivity(recovered, attention, candidate_ids)
                        if z.is_cuda:
                            torch.cuda.synchronize(z.device)
                        gradient_ms = (time.perf_counter() - started) * 1000
                        if bool(torch.isfinite(sensitivity[valid]).all()):
                            next_packet, dynamic_repairs, _ = choose_next(
                                risk, sent, valid, importance, capacity, repair_limit,
                                self.risk_threshold, sensitivity,
                            )
                            changed_repairs = int((dynamic_repairs & ~repairs).sum())
                            repairs = dynamic_repairs
                            gradient_status = 'scored'
                        else:
                            gradient_status = 'nonfinite'
                retry = bool(next_packet.any())
                if retry:
                    attempted = sent[valid].tolist()
                    payload = pack_request(repairs[valid].tolist(), attempted)
                    request.zero_()
                    request[valid] = torch.tensor(unpack_request(payload, attempted), device=z.device)
                else:
                    status = 'NACK_NO_ELIGIBLE_FEATURES'

            trace.append({
                'round': index + 1, 'reconstruction': candidate, 'ack': ack,
                'combined_snr': float(gamma[0]), 'threshold': float(threshold[0]),
                'entropy': float(uncertainty[0]), 'copies': copies,
                'erased_copies': part['erased_transmissions'],
                'features_per_copy': part['features_per_frame'],
                'repeated_features': repeated,
                'forward_symbols': part['data_complex_channel_uses'],
                'feedback_bits': 1 + int(may_retry) + len(payload),
                'eligible_repairs': eligible_repairs, 'repair_limit': int(repair_limit[0]),
                'gradient_status': gradient_status, 'gradient_ms': gradient_ms,
                'repairs_changed_vs_local_fde': changed_repairs,
                'packet_indices': chosen[valid].nonzero().flatten().tolist(),
                'requested_indices_next': request[valid].nonzero().flatten().tolist() if retry else [],
                **check_trace,
            })
            if ack:
                status = 'ACK_CRITERION_MET'
            if not retry:
                break

        return {'reconstruction': candidate, 'ack': trace[-1]['ack'],
                'status': status, 'trace': trace}
