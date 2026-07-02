# rlhf-mini

The full RLHF pipeline — preference collection, Bradley-Terry reward modeling,
KL-anchored policy optimization, reward hacking, and DPO — reproduced with exact
math on a bigram "language model" small enough to align on a laptop CPU in a
couple of minutes.

## What it does and why

RLHF is the step that turns a text-completion engine into something that follows
human preferences. Its pipeline has several moving parts that are hard to see
inside a 70B-parameter run, so this repo rebuilds each one at toy scale where
every log-prob and gradient is exact:

1. **Reference policy** — a bigram softmax model stands in for the SFT model.
2. **Human comparisons** — annotators (simulated with a hidden *gold utility*
   plus Bradley-Terry noise) pick the better of two completions. The trainer
   never sees the gold utility, only pairwise labels.
3. **Reward model** — trained on those comparisons with the Bradley-Terry loss.
   It's deliberately misspecified (unigram features vs. an order-dependent gold
   preference), like every real reward model is an imperfect proxy.
4. **RL with a KL anchor** — policy-gradient optimization of
   `r̂(y) − β·log(π(y)/π_ref(y))`. The KL term is what keeps the model from
   drifting away from its reference.
5. **Reward hacking, on demand** — set `β = 0` and watch proxy reward soar while
   gold utility collapses: the policy exploits the reward model's blind spots.
6. **DPO** — the simpler alternative that skips the reward model and rollouts
   entirely, optimizing `−log σ(β(Δlogπ(y_w) − Δlogπ(y_l)))` directly on pairs.

The final table compares all four policies on proxy reward, gold utility, and KL
to the reference — making over-optimization visible as a number, not a vibe.

Reference reading and production implementations:

- [Training language models to follow instructions with human feedback (InstructGPT)](https://arxiv.org/abs/2203.02155)
- [Direct Preference Optimization](https://arxiv.org/abs/2305.18290)
- [Hugging Face TRL](https://github.com/huggingface/trl)

## Code map

| File | Responsibility |
|---|---|
| `policy.py` | `BigramPolicy` (sampling, exact `logp`, exact `grad_logp`), the hidden `gold_utility` that plays the human, vocab constants |
| `reward_model.py` | `make_preference_pairs` (noisy Bradley-Terry labeling), `LinearRewardModel` (unigram features, BT loss, holdout accuracy) |
| `align.py` | `rl_align` (policy gradient with group baseline + KL anchor), `dpo_align` (closed-form DPO updates), `evaluate` |
| `main.py` | Orchestrates the stages and prints the comparison table with sample generations |
| `requirements.txt` | numpy only |
| `.gitignore` | caches and artifacts |

## Architecture

```mermaid
flowchart TD
    REF[Reference policy<br/>SFT stand-in] -->|sample pairs| ANN[Simulated annotators<br/>hidden gold utility + BT noise]
    ANN -->|preference pairs| RM[Reward model<br/>Bradley-Terry on unigram features]
    RM --> RL[RL alignment<br/>policy gradient + KL anchor]
    REF -.KL anchor.-> RL
    RM --> HACK[RL with beta = 0<br/>reward hacking demo]
    ANN -->|same pairs| DPO[DPO<br/>no reward model, no rollouts]
    REF -.log-ratio.-> DPO
    RL --> EVAL[Evaluation table<br/>proxy vs gold vs KL]
    HACK --> EVAL
    DPO --> EVAL
```

## Run it

```bash
pip install -r requirements.txt
python main.py
```

Expected output: reward-model holdout accuracy around 0.7–0.8, then a table where
the KL-anchored policy lifts both proxy and gold scores, the `β=0` policy posts
the best proxy score with a *negative* gold utility and degenerate samples
(reward hacking), and DPO lands near the anchored policy without ever training a
reward model.
