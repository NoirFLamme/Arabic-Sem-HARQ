"""One sentence: actual neural ACK/NACK retransmission, separately coded refs."""
import os
os.environ.update(USE_TF='0', USE_FLAX='0', TOKENIZERS_PARALLELISM='false')
import argparse
import json
import time
from pathlib import Path
import torch
from sacrebleu.metrics import CHRF
from experiment import load_model, sha, dump
from infer import check_manifest
from neural_harq import NeuralHarqSession
from digital_channel import transmit
from evaluate_digital import payload_for, recover
from subword_codec import SubwordCodec


def score_rows(rows, reference):
    # Evaluation happens after ACK/NACK decisions. Never fed back to receiver.
    metric = CHRF(word_order=0)
    for row in rows:
        candidate = row['reconstruction']
        row['candidate_chrf'] = metric.sentence_score(candidate, [reference]).score if candidate else 0.
        row['chrf'] = row['candidate_chrf']
        row['exact_match'] = candidate == reference
        row['accepted_chrf'] = row['chrf'] if row['delivery_verified'] else 0.
    return rows


def digital_rows(root, text, snr, seed, packet_loss, max_rounds):
    codec = SubwordCodec(root / 'parent/tokenizer/spiece.model')
    rows = []
    for method in ['utf8_coded_harq', 'compressed_utf8_coded_harq', 'adaptive_subword_coded_harq']:
        payload, kind = payload_for(text, method, codec)
        ch = transmit(payload, snr, seed, kind=kind, packet_loss=packet_loss, max_rounds=max_rounds)
        rows.append({
            'method': method, 'reconstruction': recover(ch, codec),
            'delivery_verified': ch['delivered'], 'crc_accepted': ch['delivered'],
            'status': 'ACK_ACCEPTED' if ch['delivered'] else 'RETRY_LIMIT_REACHED',
            'data_complex_channel_uses': ch['data_complex_channel_uses'],
            'feedback_bits': ch['feedback_bits'], 'gain_manifest_bits': 0,
            'crc_manifest_bits': 0, 'forward_control_bits': 0,
            'crc_note': 'Digital CRC is inside the convolutionally coded data frame; already included in symbols.',
            'rounds': ch['rounds'], 'decoder_rounds': ch['rounds'],
            'retransmission_requests': ch['rounds'] - 1,
            'retransmitted_frames': sum(t['physical_repetitions'] for t in ch['trace'][1:]),
            'trace': ch['trace'], 'packet_loss_probability': packet_loss,
            'physical_transmissions': sum(t['physical_repetitions'] for t in ch['trace']),
            'erased_transmissions': sum(t['erased_transmissions'] for t in ch['trace']),
            'received_transmissions': sum(t['physical_repetitions'] - t['erased_transmissions'] for t in ch['trace']),
            'note': 'Separate conventional coded-text HARQ reference; not a neural fallback.'})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--text', required=True)
    ap.add_argument('--snr', type=float, choices=[-6, 0, 6], default=6)
    ap.add_argument('--seed', type=int, default=44)
    ap.add_argument('--packet-loss', type=float, default=.3)
    ap.add_argument('--max-rounds', type=int, choices=[1, 2, 3], default=3)
    ap.add_argument('--digital-only', action='store_true')
    ap.add_argument('--include-fixed', action='store_true')
    ap.add_argument('--base-path', type=Path)
    ap.add_argument('--output', type=Path)
    args = ap.parse_args()
    if not args.text.strip() or not 0 <= args.packet_loss <= 1:
        raise ValueError('Enter text and a loss probability between zero and one.')
    check_manifest(args.root)
    torch.set_num_threads(4)
    rows = []
    start = time.monotonic()
    if not args.digital_only:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = load_model(args.root / 'parent', args.root / 'source', device, args.base_path)
        state = torch.load(args.root / 'receiver/receiver_best.pt', map_location=device, weights_only=True)
        session = NeuralHarqSession(model, state)
        z, attention, crc = session.prepare(args.text)
        rows.append(session.receive(z, attention, crc, args.snr, args.seed,
                                    args.packet_loss, args.max_rounds))
        if args.include_fixed:
            rows.append(session.receive(z, attention, crc, args.snr, args.seed,
                                        args.packet_loss, args.max_rounds, fixed_control=True))
    rows += digital_rows(args.root, args.text, args.snr, args.seed, args.packet_loss, args.max_rounds)
    result = {
        'protocol_version': 'v3.2_crc_harq', 'reference': args.text,
        'snr_db': args.snr, 'seed': args.seed, 'packet_loss_probability': args.packet_loss,
        'max_rounds': args.max_rounds, 'elapsed_seconds': time.monotonic() - start,
        'training_performed': False, 'scope': 'single user demonstration; not a test-set performance estimate',
        'receiver_checkpoint_sha256': None if args.digital_only else sha(args.root / 'receiver/receiver_best.pt'),
        'assumptions': 'Independent full-feature-frame erasures, Rician K=2 fading and AWGN. '
            'Neural reliable control header: CRC32 + gain32 bits, once per message. '
            'One reliable ACK/NACK bit per round. Perfect CSI, length/attention metadata and synchronization assumed. '
            'No pilots or control-channel coding costs simulated. Unequal neural/digital frame lengths not normalized. '
            'CRC is byte-exact error detection, not a semantic quality guarantee. No original text in the stop rule.',
        'rows': score_rows(rows, args.text)}
    output = args.output or args.root / 'user_examples' / ('harq_' + str(time.time_ns()) + '.json')
    dump(output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
