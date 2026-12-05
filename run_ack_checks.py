"""Collect round traces, fit Arabic ACK checks, and run a paired evaluation."""

import argparse
import hashlib
import json
import os
from itertools import product
from pathlib import Path
import statistics
import sys

# These models use small matrix products. Respect the batch-job override.
for name in ['OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS']:
    os.environ.setdefault(name, '1')

import numpy as np

from ack_models import LearnedTag, ReceiverCheck, fit_from_rollouts, pick_threshold
from evaluate import ROOT, V5, load_cases, write_csv
from tag_link import TAG_SYMBOLS, TagLink

CHECKS = ('baseline', 'receiver_only', 'learned_tag')


def json_lines(path):
    with path.open(encoding='utf-8') as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def fingerprint(text):
    return hashlib.sha256(' '.join(text.split()).encode()).hexdigest()


def require_disjoint(left, right):
    if set(left['article_ids']) & set(right['article_ids']) or (
        set(left['text_hashes']) & set(right['text_hashes'])
    ):
        raise ValueError('Training, calibration and evaluation require disjoint articles and text')


def identities(records):
    return {
        'article_ids': sorted({str(row['article_id']) for row in records}),
        'text_hashes': sorted({fingerprint(row['text']) for row in records}),
    }


def get_session(args):
    os.environ.update(USE_TF='0', USE_FLAX='0', TOKENIZERS_PARALLELISM='false')
    sys.path.insert(0, str(V5 / 'source'))
    import torch
    from dynamic_fir import DynamicFirSession
    from entropy_gate import GateConfig
    from experiment import load_model

    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable in this allocation')
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    model = load_model(V5 / 'parent', V5 / 'source', device, args.base_path)
    rx = torch.load(V5 / 'receiver/receiver_best.pt', map_location=device, weights_only=True)
    state = torch.load(V5 / 'selective/selective_best.pt', map_location=device, weights_only=True)
    cfg = json.loads((V5 / 'entropy/PROTOCOL.json').read_text())
    return DynamicFirSession(
        model, rx, state, initial_fraction=cfg['initial_fraction'],
        capacity_fraction=cfg['round_capacity_fraction'], risk_threshold=cfg['risk_threshold'],
        gate_config=GateConfig(theta0_db=cfg['calibrated_theta0_db'], snr_mode=cfg['default_snr_mode']),
    )


def collect_all_rounds(baseline_ack, candidate, features, erased):
    return False, {}


def collect(args):
    session = get_session(args)
    model = session.model
    fit_rows = load_cases(args.train_cases, model.tokenizer, model.max_tokens,
                          args.train_limit, args.seed, split='train')
    cal_rows = load_cases(args.calibration_cases, model.tokenizer, model.max_tokens,
                          args.calibration_limit, args.seed, split='validation')
    require_disjoint(identities(fit_rows), identities(cal_rows))
    args.out.mkdir(parents=True)
    write_json(args.out/'settings.json', protocol_settings(args))
    for label, cases in [('train', fit_rows), ('calibration', cal_rows)]:
        with (args.out/f'{label}.jsonl').open('w', encoding='utf-8', buffering=1) as out:
            for index, row in enumerate(cases, 1):
                z, attention = session.prepare([row['text']])
                for snr, loss in conditions(args):
                    trial = session.receive_trial(
                        z, attention, snr, row['seed'], loss, args.repair_fraction, args.repair_policy,
                        ack_check=collect_all_rounds,
                    )
                    trace = [
                        {name: step[name] for name in ('round', 'reconstruction', 'baseline_ack',
                                                       'receiver_features', 'erased')}
                        for step in trial['trace']
                    ]
                    out.write(json.dumps(dict(**row, snr_db=snr, frame_loss=loss, trace=trace),
                                         ensure_ascii=False)+'\n')
                if index == len(cases) or index % 10 == 0:
                    print(f'Collected {label} {index}/{len(cases)}', flush=True)
    (args.out/'complete').touch()


def scores_for_calibration(rows, receiver, tag_model):
    rx_trials, tag_trials = [], []
    for row in rows:
        source = row['text']
        link = TagLink(tag_model.encode(source), row['snr_db'], row['seed'])
        rx_steps, tag_steps = [], []
        for step in row['trace']:
            candidate = step['reconstruction']
            tag = link.advance(step['erased'])
            shared = {'baseline_ack': step['baseline_ack'], 'exact': candidate == source}
            rx_steps.append(dict(**shared, score=receiver.score(step['receiver_features'])))
            tag_steps.append(dict(**shared, score=tag_model.score(tag, candidate)
                                  if tag is not None and candidate else None))
        rx_trials.append(rx_steps)
        tag_trials.append(tag_steps)
    return rx_trials, tag_trials


def fit(args):
    if not (args.traces/'complete').exists():
        raise ValueError('Collect stage did not complete')
    train = list(json_lines(args.traces/'train.jsonl'))
    calibration = list(json_lines(args.traces/'calibration.jsonl'))
    require_disjoint(identities(train), identities(calibration))
    receiver, tag, counts = fit_from_rollouts(train, args.seed)
    rx, tg = scores_for_calibration(calibration, receiver, tag)
    rx_cal, tg_cal = pick_threshold(rx, args.retention), pick_threshold(tg, args.retention)
    args.out.mkdir(parents=True)
    np.savez(args.out/'checks.npz', mean=receiver.mean, scale=receiver.scale,
             receiver_weights=receiver.weights, receiver_bias=receiver.bias,
             projection=tag.projection, tag_weights=tag.weights, tag_bias=tag.bias)
    write_json(args.out/'calibration.json', {
        'counts': counts, 'retention_target': args.retention,
        'receiver_only': rx_cal, 'learned_tag': tg_cal,
        'train': identities(train), 'calibration': identities(calibration),
        'rollout_settings': json.loads((args.traces/'settings.json').read_text()),
    })
    challenge = []
    for row in json_lines(ROOT/'contrast_set.jsonl'):
        code = tag.encode(row['source'])
        score = tag.score(code, row['candidate'])
        challenge.append(dict(**row, verifier_score=score,
                              predicted_accept=score >= tg_cal['threshold'],
                              differing_bits=int(np.count_nonzero(code != tag.encode(row['candidate'])))))
    write_csv(args.out/'contrast_scores.csv', challenge)
    print('Calibration', rx_cal, tg_cal, flush=True)


def check_for_trial(policy, receiver, tag_model, encoded_tag, thresholds, snr, seed):
    tag_link = TagLink(encoded_tag, snr, seed) if policy == 'learned_tag' else None

    def decide(baseline_ack, candidate, features, erased):
        received = tag_link.advance(erased) if tag_link is not None else None
        score = None
        if baseline_ack and policy == 'receiver_only':
            score = receiver.score(features)
        if baseline_ack and received is not None:
            score = tag_model.score(received, candidate)
        passed = baseline_ack and (
            policy == 'baseline' or (score is not None and score >= thresholds[policy])
        )
        return passed, {
            'check_score': score, 'check_veto': baseline_ack and not passed,
            'tag_crc_valid': received is not None if tag_link is not None else None,
            'tag_symbols': len(erased) * TAG_SYMBOLS if tag_link is not None else 0,
        }

    return decide


def evaluate(args):
    from sacrebleu.metrics import CHRF

    meta = json.loads((args.checks/'calibration.json').read_text())
    for key in ('repair_fraction', 'repair_policy'):
        if protocol_settings(args)[key] != meta['rollout_settings'][key]:
            raise ValueError(f'Evaluation {key} differs from check calibration')
    session = get_session(args)
    model = session.model
    cases = load_cases(args.cases, model.tokenizer, model.max_tokens, args.limit, args.seed, split='test')
    for previous in (meta['train'], meta['calibration']):
        require_disjoint(identities(cases), previous)
    with np.load(args.checks/'checks.npz') as weights:
        receiver = ReceiverCheck(weights['mean'], weights['scale'],
                                 weights['receiver_weights'], float(weights['receiver_bias']))
        tag_model = LearnedTag(weights['projection'], weights['tag_weights'], float(weights['tag_bias']))
    thresholds = {policy: meta[policy]['threshold'] for policy in CHECKS[1:]}
    args.out.mkdir(parents=True)
    write_json(args.out/'settings.json', dict(
        **protocol_settings(args), source=str(args.cases or 'bundled V5 test split'),
        n=len(cases), check_thresholds=thresholds, protected_tag_symbols_per_copy=TAG_SYMBOLS,
    ))
    metric = CHRF(word_order=0)
    rows = []
    with (args.out/'paired_trials.jsonl').open('w', encoding='utf-8', buffering=1) as out:
        for index, row in enumerate(cases):
            source = row['text']
            code = tag_model.encode(source)
            z, attention = session.prepare([source])
            for snr, loss in conditions(args):
                pair = dict(**row, snr_db=snr, frame_loss=loss)
                offset = index % len(CHECKS)
                for policy in CHECKS[offset:] + CHECKS[:offset]:
                    gate = check_for_trial(policy, receiver, tag_model, code, thresholds, snr, row['seed'])
                    trial = session.receive_trial(z, attention, snr, row['seed'], loss,
                                                  args.repair_fraction, args.repair_policy, ack_check=gate)
                    hypothesis, trace = trial['reconstruction'], trial['trace']
                    payload = sum(step['forward_symbols'] for step in trace)
                    overhead = sum(step['tag_symbols'] for step in trace)
                    trial.update(exact=hypothesis == source,
                                 chrf=metric.sentence_score(hypothesis, [source]).score if hypothesis else 0.,
                                 payload_symbols=payload, tag_symbols=overhead,
                                 forward_symbols=payload+overhead,
                                 feedback_bits=sum(step['feedback_bits'] for step in trace),
                                 veto_rounds=sum(step['check_veto'] for step in trace),
                                 rounds=len(trace))
                    pair[policy] = trial
                check_pair(pair)
                out.write(json.dumps(pair, ensure_ascii=False)+'\n')
                rows.append(pair)
            if (index+1) % 10 == 0 or index+1 == len(cases):
                print(f'Evaluated {index+1}/{len(cases)} sentences', flush=True)
    summary, deltas, review = aggregate(rows)
    write_csv(args.out/'summary.csv', summary)
    write_csv(args.out/'paired_deltas.csv', deltas)
    if review:
        write_csv(args.out/'review_nonexact_acks.csv', review)
    print((args.out/'summary.csv').read_text(), flush=True)


def check_pair(pair):
    # The gate changes only when to stop. Shared prefixes should be identical.
    baseline = pair['baseline']['trace']
    for policy in CHECKS[1:]:
        for a, b in zip(baseline, pair[policy]['trace']):
            for field in ('packet_indices', 'erased', 'reconstruction', 'baseline_ack'):
                if a[field] != b[field]:
                    raise RuntimeError(f'Policy {policy} changed the common rollout prefix: {field}')


def aggregate(rows):
    summary, deltas, review = [], [], []
    for snr, loss in sorted({(r['snr_db'], r['frame_loss']) for r in rows}):
        group = [r for r in rows if (r['snr_db'], r['frame_loss']) == (snr, loss)]
        for policy in CHECKS:
            trials = [r[policy] for r in group]
            exact_ack = [t['ack'] and t['exact'] for t in trials]
            nonexact_ack = [t['ack'] and not t['exact'] for t in trials]
            ack = sum(t['ack'] for t in trials)
            summary.append(dict(snr_db=snr, frame_loss=loss, policy=policy, n=len(trials),
                                ack=ack, exact_ack=sum(exact_ack), nonexact_ack=sum(nonexact_ack),
                                nonexact_given_ack=sum(nonexact_ack)/ack if ack else '',
                                **{f'mean_{field}': statistics.mean(t[field] for t in trials)
                                   for field in ('exact', 'chrf', 'rounds', 'veto_rounds', 'payload_symbols',
                                                 'tag_symbols', 'forward_symbols', 'feedback_bits')}))
            for row, wrong in zip(group, nonexact_ack):
                if wrong:
                    review.append(dict(article_id=row['article_id'], snr_db=snr, frame_loss=loss, policy=policy,
                                       source=row['text'], candidate=row[policy]['reconstruction'],
                                       meaning_changed='', error_type=''))
            if policy != 'baseline':
                base = [r['baseline'] for r in group]
                base_exact = [t['ack'] and t['exact'] for t in base]
                deltas.append(dict(snr_db=snr, frame_loss=loss, policy=policy, n=len(trials),
                                   check_only_exact_ack=sum(b and not a for a,b in zip(base_exact, exact_ack)),
                                   baseline_only_exact_ack=sum(a and not b for a,b in zip(base_exact, exact_ack)),
                                   delta_nonexact_ack=sum(nonexact_ack)-sum(t['ack'] and not t['exact'] for t in base),
                                   **{f'delta_mean_{field}': statistics.mean(b[field]-a[field] for a,b in zip(base,trials))
                                      for field in ('forward_symbols', 'feedback_bits', 'rounds')}))
    return summary, deltas, review


def conditions(args):
    return product(sorted(set(args.snr)), sorted(set(args.loss)))


def protocol_settings(args):
    return dict(snr_db=sorted(set(args.snr)), frame_loss=sorted(set(args.loss)),
                repair_fraction=args.repair_fraction, repair_policy=args.repair_policy, seed=args.seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest='stage', required=True)
    collect_parser = phases.add_parser('collect')
    fit_parser = phases.add_parser('fit')
    eval_parser = phases.add_parser('evaluate')
    for phase in (collect_parser, fit_parser, eval_parser):
        phase.add_argument('--out', required=True, type=Path)
        phase.add_argument('--seed', type=int, default=52831)
    for phase in (collect_parser, eval_parser):
        phase.add_argument('--device', choices=['cpu','cuda'], default='cuda')
        phase.add_argument('--base-path', type=Path)
        phase.add_argument('--threads', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
        phase.add_argument('--snr', type=int, nargs='+', choices=[-6, 0, 6], default=[6])
        phase.add_argument('--loss', type=float, nargs='+', default=[0., .3])
        phase.add_argument('--repair-policy', choices=['fde', 'fde_dynamic_fir'], default='fde_dynamic_fir')
        phase.add_argument('--repair-fraction', type=float, default=.25)
    collect_parser.add_argument('--train-limit', type=int, default=192)
    collect_parser.add_argument('--calibration-limit', type=int, default=64)
    collect_parser.add_argument('--train-cases', type=Path)
    collect_parser.add_argument('--calibration-cases', type=Path)
    fit_parser.add_argument('--traces', required=True, type=Path)
    fit_parser.add_argument('--retention', type=float, default=.90)
    eval_parser.add_argument('--checks', required=True, type=Path)
    eval_parser.add_argument('--limit', type=int, default=64)
    eval_parser.add_argument('--cases', type=Path)
    args = parser.parse_args()
    if args.seed < 0 or args.out.exists():
        parser.error('Use a nonnegative seed and a new --out directory')
    if args.stage != 'fit' and (args.threads < 1 or not 0 < args.repair_fraction <= 1
        or any(not 0 <= loss <= 1 for loss in args.loss)):
        parser.error('Invalid thread count, repair fraction or erasure probability')
    if args.stage == 'collect' and min(args.train_limit, args.calibration_limit) < 1:
        parser.error('Collection limits must be positive')
    if args.stage == 'evaluate' and args.limit < 1:
        parser.error('Evaluation limit must be positive')
    if args.stage == 'fit' and not 0 < args.retention <= 1:
        parser.error('Retention must be in (0,1]')
    {'collect': collect, 'fit': fit, 'evaluate': evaluate}[args.stage](args)


if __name__ == '__main__':
    main()
