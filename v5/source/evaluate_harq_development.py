"""Reproducible development assessment. Never reads the reserved test split.

Fixed model/schedules; first shuffled validation examples, no result filtering.
Paired control uses identical frame random streams and maximum frame budget.
"""
import os
os.environ.update(USE_TF='0', USE_FLAX='0', TOKENIZERS_PARALLELISM='false')
import argparse
import json
import sys
import time
from pathlib import Path
import torch
from experiment import development, load_model, dump, sha
from neural_harq import NeuralHarqSession
from infer_harq import score_rows


def summarize(cases):
    output = []
    groups = sorted({(c['scope'], c['snr_db'], c['packet_loss_probability']) for c in cases})
    for scope, snr, loss in groups:
        chosen = [c for c in cases if (c['scope'], c['snr_db'], c['packet_loss_probability']) == (scope, snr, loss)]
        for method in ('neural_crc_harq', 'neural_fixed_crc_control'):
            rows = [next(r for r in c['rows'] if r['method'] == method) for c in chosen]
            n = len(rows)
            output.append({'scope': scope, 'snr_db': snr, 'packet_loss_probability': loss,
                'method': method, 'sentences': n,
                'crc_acceptance_rate': sum(r['delivery_verified'] for r in rows) / n,
                'candidate_chrf': sum(r['chrf'] for r in rows) / n,
                'accepted_chrf': sum(r['accepted_chrf'] for r in rows) / n,
                'mean_frames': sum(r['physical_transmissions'] for r in rows) / n,
                'mean_data_symbols': sum(r['data_complex_channel_uses'] for r in rows) / n,
                'mean_feedback_bits': sum(r['feedback_bits'] for r in rows) / n,
                'mean_decoder_calls': sum(r['decoder_rounds'] for r in rows) / n,
                'early_ack_cases': sum(r['delivery_verified'] and r['physical_transmissions'] < r['maximum_frame_budget'] for r in rows),
                'retry_then_ack_cases': sum(r['delivery_verified'] and r['retransmission_requests'] > 0 for r in rows)})
    return output


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--base-path', type=Path)
    ap.add_argument('--validation-n', type=int, default=16)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_model(args.root / 'parent', args.root / 'source', device, args.base_path)
    state = torch.load(args.root / 'receiver/receiver_best.pt', map_location=device, weights_only=True)
    session = NeuralHarqSession(model, state)
    validation = development(args.root / 'parent', model.tokenizer, model.max_tokens, 0, args.validation_n)['validation']
    cases = []
    plan = [('validation', r['text'], 6., .3, 44) for r in validation]
    plan += [('known_user_demo', 'شمسان لا ياكل الحرام', 6., .3, 44),
             ('known_user_demo', 'رامي طالب مجتهد وقدحصل على المرتبه الاولى في مقرر الشبكات', 6., .3, 44),
             ('known_failure_probe', 'اليمن تقع في جنوب شبه الجزيره العربيه وهي جميله جدا يا اخواني', 0., 0., 44),
             ('all_erased_edge_case', 'شمسان لا ياكل الحرام', 6., 1., 44)]
    start = time.monotonic()
    for index, (scope, text, snr, loss, seed) in enumerate(plan):
        z, attention, crc = session.prepare(text)
        rows = [session.receive(z, attention, crc, snr, seed, loss, fixed_control=fixed) for fixed in (False, True)]
        cases.append({'scope': scope, 'reference': text, 'snr_db': snr, 'packet_loss_probability': loss,
                      'seed': seed, 'rows': score_rows(rows, text)})
        result = {'version': 'v3.2_crc_harq', 'scope': 'development / known user examples / edge cases ONLY; not a fresh test',
            'selection': 'first validation-n examples after Random(403) shuffle and 4..96 token filter; no outcome filtering',
            'training_performed': False, 'test_split_read': False,
            'environment': {'device':str(device), 'torch':torch.__version__,
                'python':sys.version.split()[0], 'thread_count':4,
                'note':'CPU and CUDA can use different random streams for the same seed.'},
            'receiver_sha256': sha(args.root / 'receiver/receiver_best.pt'),
            'dataset_sha256': sha(args.root / 'parent/dataset_source.zip'),
            'elapsed_seconds': time.monotonic() - start,
            'summary': summarize(cases), 'cases': cases}
        dump(args.output, result)
        brief = [(r['method'], round(r['chrf'], 2), r['status'], r['physical_transmissions'],
                  [t['feedback'] for t in r['trace']]) for r in cases[-1]['rows']]
        print(index + 1, '/', len(plan), scope, brief, flush=True)
    print('DEVELOPMENT_ASSESSMENT_FINISHED', flush=True)


if __name__ == '__main__':
    main()
