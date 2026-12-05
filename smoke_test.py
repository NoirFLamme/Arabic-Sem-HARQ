"""Checks for both lightweight ACK models without downloading AraT5."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from ack_models import hard_negative, pick_threshold
from run_ack_checks import aggregate, check_for_trial, check_pair, fit, require_disjoint
from tag_link import TAG_SYMBOLS, TagLink, crc8


def test_tag_link():
    assert TAG_SYMBOLS == 120 and crc8(b'123456789') == 0xF4
    code = np.array([0, 1] * 16, dtype=np.uint8)
    link = TagLink(code, 45, 43)
    assert link.advance([True]) is None
    assert np.array_equal(link.advance([False, True]), code)
    assert link.total_symbols == 3 * TAG_SYMBOLS


def example(id_, text, offset):
    good = [12., .15, .2, .85, .95, .1, .9, 3.]
    poor = [2., 1.5, 2.1, .30, 0., .7, .5, 1.]
    return dict(article_id=id_, text=text, seed=20+offset, snr_db=6, frame_loss=0.,
                trace=[dict(reconstruction=hard_negative(text), baseline_ack=offset % 2 == 0,
                            receiver_features=poor, erased=[False]),
                       dict(reconstruction=text, baseline_ack=True,
                            receiver_features=good, erased=[False, False])])


def test_fit_and_calibrate():
    scored = [[dict(baseline_ack=True, exact=False, score=.1),
               dict(baseline_ack=True, exact=True, score=.9)],
              [dict(baseline_ack=True, exact=True, score=.8)]]
    assert pick_threshold(scored, 1.)['calibration_nonexact_ack'] == 0
    with TemporaryDirectory() as temp:
        root = Path(temp)
        traces = root/'traces'
        traces.mkdir()
        for split, prefix in [('train','t'), ('calibration','c')]:
            lines = [example(prefix+str(i), f'وصل عدد الركاب إلى {i+10} في محطة {prefix}', i)
                     for i in range(16)]
            (traces/f'{split}.jsonl').write_text('\n'.join(map(json.dumps, lines)))
        (traces/'settings.json').write_text('{}')
        (traces/'complete').touch()
        fit(SimpleNamespace(traces=traces, seed=42, retention=.90, out=root/'checks'))
        meta = json.loads((root/'checks/calibration.json').read_text())
        require_disjoint(meta['train'],meta['calibration'])
        assert meta['counts']['receiver_examples'] == 32
        assert meta['receiver_only']['target_met']
        assert meta['receiver_only']['calibration_nonexact_ack'] == 0
        with np.load(root/'checks/checks.npz') as npz:
            from ack_models import LearnedTag, ReceiverCheck
            rx = ReceiverCheck(npz['mean'], npz['scale'], npz['receiver_weights'], float(npz['receiver_bias']))
            tag = LearnedTag(npz['projection'], npz['tag_weights'], float(npz['tag_bias']))
        first, second = example('new', 'بلغ السعر 53 ريالاً', 1)['trace']
        assert rx.score(first['receiver_features']) < rx.score(second['receiver_features'])
        code = tag.encode(second['reconstruction'])
        assert code.shape == (32,) and np.isin(code, [0, 1]).all()
        assert tag.score(code, second['reconstruction']) >= tag.score(code, first['reconstruction'])
        for policy in ('baseline','receiver_only','learned_tag'):
            gate = check_for_trial(policy, rx, tag, code, {policy: .5}, 45, 43)
            passed, info = gate(False, '', first['receiver_features'], [True])
            assert not passed and info['tag_symbols'] == (TAG_SYMBOLS if policy == 'learned_tag' else 0)
            passed, info = gate(True, second['reconstruction'], second['receiver_features'], [False])
            assert passed and not info['check_veto']


def test_paired_metrics():
    common = dict(packet_indices=[0,1], erased=[False], reconstruction='text', baseline_ack=True)
    base = dict(trace=[common], ack=True, exact=False, chrf=90, rounds=1, veto_rounds=0,
                payload_symbols=2, tag_symbols=0, forward_symbols=2, feedback_bits=1,
                reconstruction='text')
    improved = dict(base, exact=True, chrf=100, rounds=2, veto_rounds=1)
    pair = dict(snr_db=6, frame_loss=0., article_id='x', text='source',
                baseline=base, receiver_only=improved, learned_tag=dict(base, ack=False))
    check_pair(pair)
    summary, deltas, review = aggregate([pair])
    assert summary[0]['nonexact_ack'] == 1 and summary[2]['nonexact_given_ack'] == ''
    assert deltas[0]['check_only_exact_ack'] == 1 and len(review) == 1


if __name__ == '__main__':
    test_tag_link()
    test_fit_and_calibrate()
    test_paired_metrics()
    print('ACK-check local smoke tests passed.')
