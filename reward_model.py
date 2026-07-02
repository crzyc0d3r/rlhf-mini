"""Turning human comparisons into a scalar reward.

Annotators cannot give consistent absolute scores, but they can say which of
two completions is better. The Bradley-Terry model turns those pairwise labels
into a trainable objective: P(A beats B) = sigmoid(r(A) - r(B)).

The reward model here is deliberately *misspecified*: it only sees unigram
counts, while the true preference depends on token order. That gap is what
makes reward hacking demonstrable - a policy pushed hard against this proxy
finds sequences the model loves and humans hate.
"""

import numpy as np

from policy import V


def make_preference_pairs(ref_policy, n_pairs, rng, label_noise=1.0):
    """Sample completion pairs from the reference policy and label them.

    Labels follow a Bradley-Terry process over the hidden gold utility, so a
    slightly worse completion occasionally wins - like real annotators.
    """
    from policy import gold_utility

    pairs = []
    for _ in range(n_pairs):
        a = ref_policy.sample(rng)
        b = ref_policy.sample(rng)
        margin = (gold_utility(a) - gold_utility(b)) / label_noise
        p_a_wins = 1.0 / (1.0 + np.exp(-margin))
        if rng.random() < p_a_wins:
            pairs.append((a, b))
        else:
            pairs.append((b, a))
    return pairs


class LinearRewardModel:
    """r(y) = w . unigram_counts(y), trained with the Bradley-Terry loss."""

    def __init__(self):
        self.w = np.zeros(V)

    def features(self, idxs):
        f = np.zeros(V)
        for t in idxs:
            f[t] += 1.0
        return f

    def score(self, idxs):
        return float(self.features(idxs) @ self.w)

    def fit(self, pairs, epochs=30, lr=0.05, l2=1e-3):
        for _ in range(epochs):
            for winner, loser in pairs:
                d = self.features(winner) - self.features(loser)
                s = float(d @ self.w)
                p = 1.0 / (1.0 + np.exp(-s))
                self.w += lr * ((1.0 - p) * d - l2 * self.w)
        return self

    def pair_accuracy(self, pairs):
        correct = sum(
            1 for w_seq, l_seq in pairs if self.score(w_seq) > self.score(l_seq)
        )
        return correct / len(pairs)
