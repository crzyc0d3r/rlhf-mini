"""Run the whole miniature RLHF pipeline end to end.

Stages: reference policy -> preference collection -> reward model training ->
RL with a KL anchor (and without one, to show reward hacking) -> DPO.
"""

import numpy as np

from align import dpo_align, evaluate, rl_align
from policy import BigramPolicy, to_string
from reward_model import LinearRewardModel, make_preference_pairs


def report(name, metrics, samples):
    print(
        f"{name:<28} proxy reward {metrics['proxy_reward']:7.2f} | "
        f"gold utility {metrics['gold_utility']:7.2f} | "
        f"KL to ref {metrics['kl_to_ref']:6.2f}"
    )
    print(f"{'':<28} samples: {', '.join(samples)}")


def main():
    rng = np.random.default_rng(0)

    # Stage 0: the "SFT" starting point. A fresh policy plays the role of the
    # supervised-fine-tuned model that RLHF begins from.
    ref = BigramPolicy(rng=rng)

    # Stage 1: collect human comparisons. Annotators pick the better of two
    # completions; their choices are noisy but correlated with gold utility.
    print("collecting 1200 preference pairs from the reference policy...")
    pairs = make_preference_pairs(ref, n_pairs=1200, rng=rng)

    # Stage 2: train the reward model on those comparisons (Bradley-Terry).
    rm = LinearRewardModel().fit(pairs)
    holdout = make_preference_pairs(ref, n_pairs=300, rng=rng)
    print(f"reward model holdout pair accuracy: {rm.pair_accuracy(holdout):.2f}")
    print("(decent - but it is a proxy, and proxies can be gamed)\n")

    # Stage 3: optimize the policy against the learned reward.
    print("aligning policies (a minute or two on CPU)...\n")
    anchored = rl_align(ref, rm, beta=0.15)
    hacked = rl_align(ref, rm, beta=0.0)
    dpo = dpo_align(ref, pairs)

    header = f"{'policy':<28} {'metrics':<60}"
    print(header)
    print("-" * 100)
    for name, policy in [
        ("reference (pre-RLHF)", ref),
        ("RLHF with KL anchor", anchored),
        ("RLHF, beta=0 (no anchor)", hacked),
        ("DPO", dpo),
    ]:
        eval_rng = np.random.default_rng(42)
        metrics = evaluate(policy, ref, rm, eval_rng)
        sample_rng = np.random.default_rng(7)
        samples = [to_string(policy.sample(sample_rng)) for _ in range(3)]
        report(name, metrics, samples)
        print()

    print(
        "What to notice:\n"
        "- The anchored policy improves BOTH the proxy reward and the gold\n"
        "  utility while staying close to the reference (modest KL).\n"
        "- With beta=0 the policy over-optimizes the proxy: proxy reward is\n"
        "  the highest of all, gold utility collapses, and the samples\n"
        "  degenerate into whatever tokens the reward model overvalues.\n"
        "  That is reward hacking, and the KL anchor is the standard fix.\n"
        "- DPO reaches a similar place to anchored RL with no reward model\n"
        "  and no rollouts - just the preference pairs."
    )


if __name__ == "__main__":
    main()
