"""Small check models trained from frozen V5 rollouts using NumPy."""

import math
import re

import numpy as np

from tag_link import HASH_DIM, TAG_BITS, text_features


def sigmoid(x):
    return 1. / (1. + np.exp(-np.clip(x, -40., 40.)))


class ReceiverCheck:
    def __init__(self, mean, scale, weights, bias):
        self.mean, self.scale, self.weights, self.bias = mean, scale, weights, bias

    def score(self, signals):
        x = np.clip((np.asarray(signals) - self.mean) / self.scale, -8., 8.)
        return float(sigmoid(x @ self.weights + self.bias))

    @classmethod
    def fit(cls, signals, labels):
        x, y = np.asarray(signals), np.asarray(labels)
        if len(np.unique(y)) != 2:
            raise ValueError('Receiver training requires exact and non-exact candidates')
        mean, scale = x.mean(0), np.maximum(x.std(0), .001)
        x = np.clip((x - mean) / scale, -8., 8.)
        w, b = np.zeros(x.shape[1]), 0.
        for _ in range(350):
            error = sigmoid(x @ w + b) - y
            w -= .1 * (x.T @ error / len(x) + .01 * w)
            b -= .1 * error.mean()
        return cls(mean, scale, w, b)


def sign(x):
    return np.where(x >= 0, 1., -1.).astype(np.float32)


class LearnedTag:
    """Shared projection to hard 32-bit codes and a weighted bit-agreement head."""

    def __init__(self, projection, weights, bias):
        self.projection, self.weights, self.bias = projection, weights, bias

    def encode(self, text):
        return (text_features(text) @ self.projection >= 0).astype(np.uint8)

    def score(self, received_tag, candidate):
        agreement = np.where(received_tag == self.encode(candidate), 1., -1.)
        return float(sigmoid(agreement @ self.weights + self.bias))

    @classmethod
    def fit(cls, pairs, seed, epochs=24, batch_size=64):
        rng = np.random.default_rng(seed)
        if {y for _, _, y in pairs} != {0, 1}:
            raise ValueError('Tag training requires both positive and negative pairs')
        projection = rng.normal(0., .36, (HASH_DIM, TAG_BITS)).astype(np.float32)
        weights = np.full(TAG_BITS, .25, dtype=np.float32)
        bias = -6.
        # The forward pass uses hard bits. Smooth tanh derivatives provide a
        # straight-through gradient for the encoder's sign quantizer.
        for _ in range(epochs):
            order = rng.permutation(len(pairs))
            for start in range(0, len(order), batch_size):
                batch = [pairs[i] for i in order[start:start + batch_size]]
                x = np.stack([text_features(a) for a, _, _ in batch])
                q = np.stack([text_features(b) for _, b, _ in batch])
                y = np.asarray([label for _, _, label in batch], dtype=np.float32)
                xz, qz = x @ projection, q @ projection
                xb, qb = sign(xz), sign(qz)
                agreement = xb * qb
                error = (sigmoid(agreement @ weights + bias) - y) / len(y)
                grad_x = (error[:, None] * weights * qb) * (1. - np.tanh(xz)**2)
                grad_q = (error[:, None] * weights * xb) * (1. - np.tanh(qz)**2)
                projection -= .65 * (x.T @ grad_x + q.T @ grad_q)
                weights = np.clip(weights - .025 * (agreement.T @ error), .01, 1.)
                bias -= .025 * float(error.sum())
        return cls(projection, weights, bias)


def hard_negative(text):
    """A changed numeral or deleted explicit negation supplies a controlled negative."""
    number = re.search(r'\d+', text)
    if number:
        raw = number.group()
        first = int(raw[0])
        changed = chr(ord(raw[0]) - first + ((first + 1) % 10)) + raw[1:]
        return text[:number.start()] + changed + text[number.end():]
    marker = re.search(r'(?<!\w)(?:لم|لن|ليس|ليست)(?=\s)', text)
    if marker:
        return (text[:marker.start()] + text[marker.end():]).strip()
    return None


def fit_from_rollouts(rows, seed):
    signals, labels, pairs = [], [], set()
    sources = {r['text'] for r in rows}
    for source in sources:
        pairs.add((source, source, 1))
        negative = hard_negative(source)
        if negative:
            pairs.add((source, negative, 0))
    for row in rows:
        for step in row['trace']:
            candidate = step['reconstruction']
            if not candidate:
                continue
            exact = int(candidate == row['text'])
            signals.append(step['receiver_features'])
            labels.append(exact)
            pairs.add((row['text'], candidate, exact))
    return ReceiverCheck.fit(signals, labels), LearnedTag.fit(sorted(pairs), seed), {
        'receiver_examples': len(labels), 'receiver_exact_examples': sum(labels),
        'tag_pairs': len(pairs), 'tag_positives': sum(pair[2] for pair in pairs),
    }


def pick_threshold(scored, retention):
    """Replay each trace and retain a target fraction of baseline exact ACKs."""
    baseline_exact = 0
    for trial in scored:
        first = next((step for step in trial if step['baseline_ack']), None)
        baseline_exact += bool(first and first['exact'])
    target = math.ceil(baseline_exact * retention)
    candidates = sorted({0., 1.} | {
        step['score']
        for trial in scored for step in trial
        if step['baseline_ack'] and step['score'] is not None
    })
    feasible = []
    for threshold in candidates:
        selected = [next((step for step in trial if step['baseline_ack']
                          and step['score'] is not None and step['score'] >= threshold), None)
                    for trial in scored]
        exact = sum(bool(step and step['exact']) for step in selected)
        wrong = sum(bool(step and not step['exact']) for step in selected)
        if exact >= target:
            feasible.append((wrong, -exact, threshold))
    # If validation has no exact ACKs there is no basis for calibrating a veto.
    chosen = min(feasible) if feasible and baseline_exact else None
    return {
        'threshold': chosen[2] if chosen else 0.,
        'target_met': bool(chosen),
        'baseline_exact_ack': baseline_exact,
        'minimum_exact_ack': target,
        'calibration_exact_ack': -chosen[1] if chosen else None,
        'calibration_nonexact_ack': chosen[0] if chosen else None,
    }
