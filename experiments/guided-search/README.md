# Guided decoding: a synthetic check

Does the guidance path do what it says — let a token-level value model steer
the search toward better answers than the search finds alone? This is a
small, fully synthetic check of the mechanism, not a language benchmark.

## Protocol

**Task.** Prompts are all 121 pairs `(a, b)` with `a, b` in `0..10`. The
answer is `c = (a + b) mod 11`, emitted as the tokens `c` then `EOS`
(`EOS = 11`).

**Generator.** A GRU language model (hidden 32; embeddings, one `GRUCell`,
output layer) trained on 200 random `(a, b)` pairs to emit `[c, EOS]`:
cross-entropy on `c` plus 0.2 × cross-entropy on `EOS` after `c`, Adam
(lr 0.02), 350 steps, one model per seed. The 200 examples leave it at about
82% accuracy on the 121 prompts.

**Guide.** A token-level value model of the same size reads the prompt and
the prefix so far and scores every candidate next token (one `GRUCell` step
per candidate). It is trained on outcome labels for every
`(prompt, candidate digit)` pair — label 1 iff the candidate is the correct
answer — with binary cross-entropy, Adam (lr 0.01), 800 steps. This is the
role of a value model or process reward model in value-guided search (e.g.
the token-level value model of Wang et al., 2025, arXiv:2505.17373, trained
on rollout outcomes). Here every candidate is labelled exactly and the value
model sees more supervision than the generator (1,331 labelled candidate
pairs against 200 generator examples), so the table tests the mechanism, not
sample efficiency.

**Guided search.** `beamgrad.beam_search` with beam 4, `eos_token=EOS`,
`min_length=2`, two steps, over the 121 prompts in one batch. `guidance_fn`
returns `log sigmoid(value logit)` for each candidate answer token at step 0
(the answer step); step 1 (`EOS`) is unguided. `guidance_scale` is λ.
Accuracy is the fraction of prompts whose best beam is `[c, EOS]` with `c`
correct. λ = 0 is the plain search.

**Seeds.** 8 seeds. `python experiments/guided-search/run.py --seeds 8`
writes [`results/results.json`](results/results.json); it runs on the CPU in
about a minute per seed with one thread.

## Results

Mean ± std over 8 seeds (121 prompts each):

| method | accuracy | wins vs plain beam | mean gain |
|---|---|---|---:|
| LM greedy (teacher-forced argmax) | 0.8233 ± 0.0242 | | |
| beam search, λ = 0 | 0.8233 ± 0.0242 | | |
| beam search + guide, λ = 0.5 | 0.8378 ± 0.0233 | 7/8 | +0.0145 |
| beam search + guide, λ = 1 | 0.8771 ± 0.0267 | 8/8 | +0.0537 |
| beam search + guide, λ = 2 | 0.9463 ± 0.0182 | 8/8 | +0.1229 |
| beam search + guide, λ = 4 | 0.9680 ± 0.0190 | 8/8 | +0.1446 |
| value model alone (argmax over candidates) | 1.0000 ± 0.0000 | | |

Plain beam search returns the generator's greedy answer on every seed: with
only `c` then `EOS` to decode, beam 4 cannot find anything the generator's
first choice did not already prefer. The guide changes which candidates the
search keeps and which beam wins: at λ = 4 accuracy rises by 14.5 points on
average, and by 11.6 to 17.4 points on every seed.

## What this shows and what it does not

- It shows that guidance reaches the search exactly as specified: the beams
  and scores are those of the hard beam search over
  `log_probs + guidance_scale * guidance`, here recovered through
  `beam_search(guidance_fn=...)`, and that a token-level value model trained
  on outcome labels can fix a weak generator's errors.
- It is not a language benchmark, and it does not show sample efficiency: the
  value model is trained on exact labels for every candidate. Nor does it
  show that one guidance scale transfers. In practice, choose λ on validation
  data and judge the returned beams by the task metric: at a large enough
  scale the search maximises the guide alone, and a wrong guide will be
  followed.
