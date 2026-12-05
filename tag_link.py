"""Protected 32-bit tag carried by the same physical copies as the payload."""

import hashlib
import re
import unicodedata
from functools import lru_cache

import numpy as np

TAG_BITS = 32
CHECK_BITS = 8
REPETITIONS = 3
TAG_SYMBOLS = (TAG_BITS + CHECK_BITS) * REPETITIONS
HASH_DIM = 2048


@lru_cache(maxsize=8192)
def text_features(text):
    """Preserve digits, short function words and spelling in Arabic n-grams."""
    text = " ".join(unicodedata.normalize('NFC', text).split())
    words = re.findall(r'\w+|[^\w\s]', text, flags=re.UNICODE)
    bounded = '^' + text + '$'
    grams = ['w:' + word for word in words]
    grams += ['w2:' + a + ' ' + b for a, b in zip(words, words[1:])]
    for n in (2, 3, 4):
        grams += ['c:' + bounded[i:i+n] for i in range(len(bounded) - n + 1)]
    vector = np.zeros(HASH_DIM, dtype=np.float32)
    for gram in grams:
        code = int.from_bytes(hashlib.blake2s(gram.encode(), digest_size=4).digest(), 'little')
        vector[code % HASH_DIM] += 1 if code & (1 << 31) else -1
    return vector / max(float(np.linalg.norm(vector)), 1.)


def crc8(data):
    remainder = 0
    for byte in data:
        remainder ^= int(byte)
        for _ in range(8):
            remainder = ((remainder << 1) ^ (0x07 if remainder & 0x80 else 0)) & 255
    return remainder


class TagLink:
    def __init__(self, tag, snr_db, seed):
        self.tag = np.asarray(tag, dtype=np.uint8)
        if self.tag.shape != (TAG_BITS,) or not np.isin(self.tag, [0, 1]).all():
            raise ValueError('Expected a binary 32-bit tag')
        self.total_symbols = 0
        self.n0 = 10. ** (-snr_db / 10.)
        self.rng = np.random.default_rng([seed, 321824])
        self.rx = np.zeros(TAG_BITS + CHECK_BITS)
        self.received = None
        check = np.unpackbits(np.array([crc8(np.packbits(self.tag))], dtype=np.uint8))
        self.modulated = 1. - 2. * np.repeat(np.concatenate((self.tag, check)), REPETITIONS)

    def advance(self, erased):
        for lost in erased:
            self.total_symbols += TAG_SYMBOLS
            if lost:
                continue
            count = self.modulated.size
            h = np.sqrt(2 / 3) + (self.rng.normal(size=count) +
                                   1j * self.rng.normal(size=count)) / np.sqrt(6)
            noise = (self.rng.normal(size=count) +
                     1j * self.rng.normal(size=count)) * np.sqrt(self.n0 / 2)
            obs = h * self.modulated + noise
            self.rx += np.real(np.conj(h) * obs).reshape(-1, REPETITIONS).sum(-1)
            bits = (self.rx < 0).astype(np.uint8)
            packed = np.packbits(bits)
            if crc8(packed[:-1]) == packed[-1]:
                self.received = bits[:TAG_BITS].copy()
        return self.received
