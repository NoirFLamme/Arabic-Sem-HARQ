"""Run FDE-only and dynamic FIR on paired Arabic V5 channel trials."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parent
V5 = ROOT / 'v5'
POLICIES = ('fde', 'fde_dynamic_fir')


def load_cases(cases_path, tokenizer, max_tokens, limit, seed, split="validation"):
    if cases_path:
        records = [json.loads(line) for line in cases_path.read_text(encoding='utf-8').splitlines()
                   if line.strip()]
    else:
        with zipfile.ZipFile(V5 / 'parent/dataset_source.zip') as archive:
            records = [json.loads(line) for line in archive.read(f'{split}.jsonl').splitlines()
                       if line.strip()]
        random.Random(seed).shuffle(records)

    previous_articles = {str(json.loads(line)['article_id'])
                         for line in (ROOT / 'pilot.jsonl').read_text().splitlines()}
    selected, groups, texts = [], set(), set()
    for row in records:
        text = row['text']
        if not isinstance(text, str) or not text.strip():
            raise ValueError('Each example must contain nonempty text')
        article = str(row.get('article_id', hashlib.sha256(text.encode()).hexdigest()[:16]))
        if article in groups or text in texts or (not cases_path and article in previous_articles):
            continue
        if not 4 <= len(tokenizer(text)['input_ids']) <= max_tokens:
            continue
        groups.add(article)
        texts.add(text)
        trial_seed = row.get('seed')
        if trial_seed is None:
            digest = hashlib.sha256(f'{seed}:{article}'.encode()).digest()
            trial_seed = int.from_bytes(digest[:8], 'little') % (2**63)
        selected.append(dict(article_id=article, text=text, seed=int(trial_seed)))
        if len(selected) == limit:
            break
    if not selected:
        raise ValueError('No cases survived the V5 token limit and deduplication')
    return selected


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(pairs):
    rows = []
    conditions = sorted({(pair['snr_db'], pair['frame_loss']) for pair in pairs})
    for snr, loss in conditions:
        group = [p for p in pairs if (p['snr_db'], p['frame_loss']) == (snr, loss)]
        for policy in POLICIES:
            trials = [p[policy] for p in group]
            rows.append(dict(
                snr_db=snr, frame_loss=loss, policy=policy, n=len(group),
                exact=sum(t['exact'] for t in trials),
                ack=sum(t['ack'] for t in trials),
                wrong_ack=sum(t['ack'] and not t['exact'] for t in trials),
                mean_chrf=statistics.mean(t['chrf'] for t in trials),
                mean_forward_symbols=statistics.mean(t['forward_symbols'] for t in trials),
                mean_feedback_bits=statistics.mean(t['feedback_bits'] for t in trials),
                mean_trial_ms=statistics.mean(t['trial_ms'] for t in trials),
                mean_gradient_ms=statistics.mean(t['gradient_ms'] for t in trials),
                gradient_passes=sum(t['gradient_passes'] for t in trials),
                changed_request_rounds=sum(t['changed_request_rounds'] for t in trials),
            ))
    return rows


def paired_deltas(pairs):
    rows = []
    for snr, loss in sorted({(pair['snr_db'], pair['frame_loss']) for pair in pairs}):
        group = [p for p in pairs if (p['snr_db'], p['frame_loss']) == (snr, loss)]
        old = [p['fde'] for p in group]
        new = [p['fde_dynamic_fir'] for p in group]
        matched = list(zip(old, new))
        rows.append(dict(
            snr_db=snr, frame_loss=loss, n=len(group),
            dynamic_only_exact=sum(b['exact'] and not a['exact'] for a, b in matched),
            fde_only_exact=sum(a['exact'] and not b['exact'] for a, b in matched),
            mean_delta_chrf=statistics.mean(b['chrf'] - a['chrf'] for a, b in matched),
            mean_delta_forward_symbols=statistics.mean(
                b['forward_symbols'] - a['forward_symbols'] for a, b in matched),
            mean_delta_feedback_bits=statistics.mean(b['feedback_bits'] - a['feedback_bits']
                                                      for a, b in matched),
        ))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True, help='A new output directory')
    parser.add_argument('--base-path', type=Path, help='Local AraT5 base checkpoint directory')
    parser.add_argument('--cases', type=Path, help='Optional JSONL. Defaults to packaged validation.')
    parser.add_argument('--limit', type=int, default=8)
    parser.add_argument('--snr', type=int, nargs='+', choices=(-6, 0, 6), default=[6])
    parser.add_argument('--loss', type=float, nargs='+', default=[0., .3])
    parser.add_argument('--seed', type=int, default=52831)
    parser.add_argument('--repair-fraction', type=float, default=.25)
    parser.add_argument('--device', choices=('cpu', 'cuda', 'auto'), default='auto')
    parser.add_argument('--threads', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
    args = parser.parse_args()
    if args.limit < 1 or args.threads < 1 or not 0 < args.repair_fraction <= 1:
        parser.error('Use positive limits and a repair fraction in (0, 1]')
    if any(not 0 <= loss <= 1 for loss in args.loss):
        parser.error('Frame loss probabilities must be in [0, 1]')
    if args.base_path and not args.base_path.is_dir():
        parser.error('--base-path must point to an existing base checkpoint directory')

    os.environ.update(USE_TF='0', USE_FLAX='0', TOKENIZERS_PARALLELISM='false')
    sys.path.insert(0, str(V5 / 'source'))
    import torch
    from sacrebleu.metrics import CHRF
    from dynamic_fir import DynamicFirSession
    from entropy_gate import GateConfig
    from experiment import load_model

    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA was requested but PyTorch cannot see an allocated GPU')
    device = torch.device('cuda' if args.device == 'auto' and torch.cuda.is_available()
                          else 'cpu' if args.device == 'auto' else args.device)
    torch.set_num_threads(args.threads)
    model = load_model(V5 / 'parent', V5 / 'source', device, args.base_path)
    receiver = torch.load(V5 / 'receiver/receiver_best.pt', map_location=device, weights_only=True)
    selected = torch.load(V5 / 'selective/selective_best.pt', map_location=device, weights_only=True)
    cfg = json.loads((V5 / 'entropy/PROTOCOL.json').read_text())
    session = DynamicFirSession(
        model, receiver, selected, initial_fraction=cfg['initial_fraction'],
        capacity_fraction=cfg['round_capacity_fraction'], risk_threshold=cfg['risk_threshold'],
        gate_config=GateConfig(theta0_db=cfg['calibrated_theta0_db'], snr_mode=cfg['default_snr_mode'])
    )
    cases = load_cases(args.cases, model.tokenizer, model.max_tokens, args.limit, args.seed)
    snrs, losses = sorted(set(args.snr)), sorted(set(args.loss))
    args.out.mkdir(parents=True, exist_ok=False)
    config = dict(source=str(args.cases) if args.cases else 'packaged V5 validation; pilot excluded',
                  n=len(cases), seed=args.seed, snr_db=snrs, frame_loss=losses,
                  repair_fraction=args.repair_fraction, device=str(device),
                  torch=str(torch.__version__), protocol=cfg, weights_updated=False)
    (args.out / 'config.json').write_text(json.dumps(config, indent=2))
    (args.out / 'cases.jsonl').write_text(
        ''.join(json.dumps(case, ensure_ascii=False) + '\n' for case in cases), encoding='utf-8')
    print(f'Running {len(cases)} sentences on {device}', flush=True)

    metric = CHRF(word_order=0)
    pairs = []
    with (args.out / 'paired_trials.jsonl').open('w', encoding='utf-8', buffering=1) as output:
        for index, case in enumerate(cases):
            z, attention = session.prepare([case['text']])
            for snr in snrs:
                for loss in losses:
                    pair = dict(**case, snr_db=snr, frame_loss=loss)
                    # Alternate order so that first-use overhead does not always hit one arm.
                    order = POLICIES if len(pairs) % 2 == 0 else POLICIES[::-1]
                    for policy in order:
                        if device.type == 'cuda':
                            torch.cuda.synchronize()
                        start = time.perf_counter()
                        trial = session.receive_trial(
                            z, attention, snr, case['seed'], loss, args.repair_fraction, policy
                        )
                        if device.type == 'cuda':
                            torch.cuda.synchronize()
                        trial_ms = (time.perf_counter() - start) * 1000
                        text = trial['reconstruction']
                        trace = trial['trace']
                        trial.update(
                            exact=text == case['text'],
                            chrf=metric.sentence_score(text, [case['text']]).score if text else 0.,
                            trial_ms=trial_ms,
                            **{key: sum(row[key] for row in trace)
                               for key in ('forward_symbols', 'feedback_bits', 'gradient_ms')},
                            gradient_passes=sum(row['gradient_status'] == 'scored' for row in trace),
                            changed_request_rounds=sum(row['repairs_changed_vs_local_fde'] > 0
                                                       for row in trace),
                        )
                        pair[policy] = trial
                    old_trace, new_trace = (pair[p]['trace'] for p in POLICIES)
                    if old_trace[0]['packet_indices'] != new_trace[0]['packet_indices']:
                        raise RuntimeError('Paired arms disagree on the initial packet')
                    for old, new in zip(old_trace, new_trace):
                        if old['erased_copies'] != new['erased_copies']:
                            raise RuntimeError('Paired arms disagree on the matched frame losses')
                    output.write(json.dumps(pair, ensure_ascii=False) + '\n')
                    pairs.append(pair)
            print(f'Completed {index + 1}/{len(cases)} articles', flush=True)
    write_csv(args.out / 'summary.csv', summarize(pairs))
    write_csv(args.out / 'paired_deltas.csv', paired_deltas(pairs))
    print((args.out / 'paired_deltas.csv').read_text(), flush=True)


if __name__ == '__main__':
    main()
