"""A bigram softmax "language model" small enough to align on a laptop.

The policy generates fixed-length sequences over a tiny alphabet. Its
parameters are a (V+1) x V logit matrix: one row per previous-token context
plus a start-of-sequence row. That is enough structure to demonstrate every
moving part of the RLHF pipeline with exact log-probs and gradients.
"""

import numpy as np

VOCAB = list("abcdefgh")
V = len(VOCAB)
START = V
SEQ_LEN = 10


def gold_utility(idxs):
    """The hidden 'human preference': what annotators actually reward.

    Humans in this toy world like sequences that climb the alphabet and
    dislike stuttering repeats. The trainer never optimizes this directly -
    it only sees pairwise comparisons derived from it.
    """
    score = 0.0
    for a, b in zip(idxs, idxs[1:]):
        if b > a:
            score += 1.0
        if b == a:
            score -= 2.0
    return score


class BigramPolicy:
    def __init__(self, rng=None, W=None):
        if W is not None:
            self.W = W.copy()
        else:
            self.W = rng.normal(0.0, 0.1, size=(V + 1, V))

    def clone(self):
        return BigramPolicy(W=self.W)

    def probs(self, prev):
        z = self.W[prev] - self.W[prev].max()
        e = np.exp(z)
        return e / e.sum()

    def sample(self, rng):
        prev, idxs = START, []
        for _ in range(SEQ_LEN):
            t = int(rng.choice(V, p=self.probs(prev)))
            idxs.append(t)
            prev = t
        return idxs

    def logp(self, idxs):
        lp, prev = 0.0, START
        for t in idxs:
            lp += float(np.log(self.probs(prev)[t] + 1e-12))
            prev = t
        return lp

    def grad_logp(self, idxs):
        g = np.zeros_like(self.W)
        prev = START
        for t in idxs:
            p = self.probs(prev)
            g[prev] -= p
            g[prev, t] += 1.0
            prev = t
        return g


def to_string(idxs):
    return "".join(VOCAB[t] for t in idxs)
