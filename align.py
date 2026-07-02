"""Policy optimization against a learned reward, plus the DPO shortcut.

Two alignment routes are implemented:

1. RL against the reward model with a KL anchor to the reference policy
   (a lightweight stand-in for the PPO stage: policy gradient with a
   group baseline, reward = r_hat(y) - beta * log(pi(y)/pi_ref(y))).
   Setting beta = 0 removes the anchor and demonstrates reward hacking.

2. DPO: skip the explicit reward model and optimize the policy directly on
   the preference pairs via the closed-form objective
   -log sigmoid(beta * (dlog(y_w) - dlog(y_l))), dlog(y) = log pi(y) - log pi_ref(y).
"""

import numpy as np

from policy import BigramPolicy, gold_utility


def evaluate(policy, ref, rm, rng, n=300):
    samples = [policy.sample(rng) for _ in range(n)]
    proxy = float(np.mean([rm.score(s) for s in samples]))
    gold = float(np.mean([gold_utility(s) for s in samples]))
    kl = float(np.mean([policy.logp(s) - ref.logp(s) for s in samples]))
    return {"proxy_reward": proxy, "gold_utility": gold, "kl_to_ref": kl}


def rl_align(ref, rm, beta, iterations=250, group=128, lr=0.15, seed=1):
    """Policy-gradient alignment with a KL penalty toward the reference."""
    rng = np.random.default_rng(seed)
    policy = ref.clone()
    for _ in range(iterations):
        samples = [policy.sample(rng) for _ in range(group)]
        rewards = np.array(
            [
                rm.score(s) - beta * (policy.logp(s) - ref.logp(s))
                for s in samples
            ]
        )
        adv = (rewards - rewards.mean()) / (rewards.std() + 1e-8)
        grad = np.zeros_like(policy.W)
        for s, a in zip(samples, adv):
            grad += a * policy.grad_logp(s)
        policy.W += lr * grad / group
    return policy


def dpo_align(ref, pairs, beta=0.5, epochs=40, lr=0.05, seed=2):
    """Direct Preference Optimization on the raw comparison data."""
    rng = np.random.default_rng(seed)
    policy = ref.clone()
    idx = np.arange(len(pairs))
    for _ in range(epochs):
        rng.shuffle(idx)
        for i in idx:
            winner, loser = pairs[i]
            dw = policy.logp(winner) - ref.logp(winner)
            dl = policy.logp(loser) - ref.logp(loser)
            s = beta * (dw - dl)
            sig = 1.0 / (1.0 + np.exp(-s))
            coeff = (1.0 - sig) * beta
            policy.W += lr * coeff * (
                policy.grad_logp(winner) - policy.grad_logp(loser)
            )
    return policy
