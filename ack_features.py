"""Features available at the receiver when it considers an ACK."""

from difflib import SequenceMatcher

import torch


def decoder_features(ids, logits, tokenizer, previous, current):
    # The stop rule already computes mean entropy. Preserve upper-tail
    # uncertainty and the least-supported generated token as additional cues.
    distributions = torch.stack([step[0] for step in logits]).float().log_softmax(-1)
    targets = ids[0, 1:len(logits) + 1]
    eos = (targets == tokenizer.eos_token_id).nonzero().flatten()
    evaluated = targets.ne(tokenizer.pad_token_id)
    if eos.numel():
        evaluated[int(eos[0]) + 1:] = False
    log_p = distributions[evaluated]
    tokens = targets[evaluated]
    if tokens.numel():
        prob = log_p.exp()
        entropy = -(prob * log_p.masked_fill(~torch.isfinite(log_p), 0)).sum(-1)
        tail_entropy = float(torch.quantile(entropy, .90))
        min_selected_probability = float(log_p.gather(1, tokens[:, None]).exp().min())
    else:
        tail_entropy, min_selected_probability = 0., 0.
    agreement = SequenceMatcher(None, previous, current, autojunk=False).ratio() if previous else 0.
    return tail_entropy, min_selected_probability, agreement
