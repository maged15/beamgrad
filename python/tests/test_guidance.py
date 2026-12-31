# SPDX-License-Identifier: MIT
"""Guided beam search: guidance scores added to the log-probabilities before the search."""

import math

import pytest
import torch
from torch import nn

import beamgrad
from beamgrad import BeamOptions, beam_search, decode, estimators, final_scores, losses, search


def random_log_probs(*shape, seed=0, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    return torch.log_softmax(torch.randn(*shape, generator=g) * 2.0, dim=-1).to(dtype)


def random_scores(*shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g) * 0.7


OPTIONS = [
    BeamOptions(beam_size=3),
    BeamOptions(beam_size=4, eos_token=2, min_length=2, length_penalty_alpha=0.6),
    BeamOptions(beam_size=3, eos_token=1, banned_tokens=[4, 5], no_repeat_ngram_size=2, repetition_penalty=1.5),
    BeamOptions(beam_size=4, eos_token=(2, 7, 9), min_length=2, length_penalty_alpha=0.6),
]


# ---------------------------------------------------------------------------
# Guidance is the search over the summed rows
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("options", OPTIONS)
def test_final_scores_decode_and_search_match_the_summed_rows(options):
    B, T, K, V = 2, 6, options.beam_size, 11
    x = random_log_probs(B, T, K, V, seed=1)
    g = random_scores(B, T, K, V, seed=2)
    z = x + 0.6 * g  # the same float32 sum the library forms

    assert torch.equal(final_scores(x, options, guidance=g, guidance_scale=0.6), final_scores(z, options))
    assert torch.equal(final_scores(x, options, guidance=g), final_scores(x + g, options))
    assert torch.equal(final_scores(x, options, guidance=g, guidance_scale=-0.6), final_scores(x - 0.6 * g, options))

    got, expected = decode(x, options, guidance=g, guidance_scale=0.6), decode(z, options)
    for name in expected._fields:
        assert torch.equal(getattr(got, name), getattr(expected, name)), name

    got, expected = search(x, options, guidance=g, guidance_scale=0.6), search(z, options)
    for name in ("scores", "sequences", "lengths", "raw_scores"):
        assert torch.equal(getattr(got, name), getattr(expected, name)), name
    for name in expected.trace._fields:
        assert torch.equal(getattr(got.trace, name), getattr(expected.trace, name)), name
    assert len(got.step_log_probs) == T
    for a, b in zip(got.step_log_probs, expected.step_log_probs, strict=True):
        assert torch.equal(a, b)


def test_unbatched_and_steps_match_the_summed_rows():
    options = BeamOptions(beam_size=3, eos_token=2, min_length=1, length_penalty_alpha=0.5)
    x = random_log_probs(2, 5, 3, 10, seed=3)
    g = random_scores(2, 5, 3, 10, seed=4)
    z = x + 0.4 * g
    steps = [5, 3]

    assert torch.equal(final_scores(x, options, steps, guidance=g, guidance_scale=0.4), final_scores(z, options, steps))
    assert torch.equal(final_scores(x[0], options, guidance=g[0], guidance_scale=0.4), final_scores(z[0], options))
    assert torch.equal(
        search(x, options, steps, guidance=g, guidance_scale=0.4).sequences, search(z, options, steps).sequences
    )
    unbatched = search(x[0], options, guidance=g[0], guidance_scale=0.4)
    assert torch.equal(unbatched.scores, search(z[0], options).scores)
    for a, b in zip(unbatched.step_log_probs, z[0].unbind(0), strict=True):
        assert torch.equal(a, b)


def test_zero_guidance_is_a_no_op():
    options = BeamOptions(beam_size=4, eos_token=2, length_penalty_alpha=0.6)
    x = random_log_probs(2, 6, 4, 11, seed=5)
    zeros = torch.zeros_like(x)
    assert torch.equal(final_scores(x, options, guidance=zeros), final_scores(x, options))
    a, b = decode(x, options, guidance=zeros), decode(x, options)
    for name in b._fields:
        assert torch.equal(getattr(a, name), getattr(b, name)), name
    # Exact zero also keeps the sum's arithmetic identical for the gradients.
    xa = x.clone().requires_grad_(True)
    xb = x.clone().requires_grad_(True)
    final_scores(xa, options).sum().backward()
    final_scores(xb, options, guidance=zeros).sum().backward()
    assert torch.equal(xa.grad, xb.grad)


def test_guidance_is_read_in_float32_for_low_precision_rows():
    options = BeamOptions(beam_size=3, eos_token=2, length_penalty_alpha=0.6)
    x32 = random_log_probs(2, 5, 3, 9, seed=6)
    g = random_scores(2, 5, 3, 9, seed=7)
    for dtype in (torch.float16, torch.bfloat16):
        x = x32.to(dtype)
        got = final_scores(x, options, guidance=g, guidance_scale=0.5)
        # The rows are widened exactly, then summed with the guide in float32.
        expected = final_scores(x.float() + 0.5 * g, options)
        assert torch.equal(got, expected), dtype


# ---------------------------------------------------------------------------
# Gradients
# ---------------------------------------------------------------------------


def test_gradient_flows_through_the_sum_to_both_inputs():
    options = BeamOptions(beam_size=4, eos_token=2, min_length=2, length_penalty_alpha=0.6)
    x = random_log_probs(2, 6, 4, 11, seed=8)
    g = random_scores(2, 6, 4, 11, seed=9)
    weights = torch.linspace(-1.0, 1.0, 4)

    xr = x.clone().requires_grad_(True)
    gr = g.clone().requires_grad_(True)
    (final_scores(xr, options, guidance=gr, guidance_scale=0.8) * weights).sum().backward()

    xm = (x + 0.8 * g).clone().requires_grad_(True)
    (final_scores(xm, options) * weights).sum().backward()
    assert torch.equal(xr.grad, xm.grad)
    assert torch.equal(gr.grad, 0.8 * xm.grad)


def test_guidance_gradient_matches_finite_differences():
    options = BeamOptions(beam_size=3, length_penalty_alpha=0.4)
    x = random_log_probs(2, 4, 3, 8, seed=10)
    g = random_log_probs(2, 4, 3, 8, seed=11)
    weights = torch.tensor([0.7, -0.3, 1.1])
    scale = 0.5

    gr = g.clone().requires_grad_(True)
    (final_scores(x, options, guidance=gr, guidance_scale=scale) * weights).sum().backward()
    eps = 1e-3
    rng = torch.Generator().manual_seed(0)
    flat = torch.randperm(g.numel(), generator=rng)[:30].tolist()
    nonzero = gr.grad.flatten().nonzero().flatten().tolist()
    for i in flat + nonzero:
        gp, gm = g.clone().flatten(), g.clone().flatten()
        gp[i] += eps
        gm[i] -= eps
        fp = (final_scores(x, options, guidance=gp.view_as(g), guidance_scale=scale) * weights).sum()
        fm = (final_scores(x, options, guidance=gm.view_as(g), guidance_scale=scale) * weights).sum()
        numeric = (fp - fm).item() / (2 * eps)
        assert math.isclose(numeric, gr.grad.flatten()[i].item(), abs_tol=2e-3), i


def test_guidance_gradient_dtype_follows_guidance():
    options = BeamOptions(beam_size=2)
    x = random_log_probs(3, 2, 8, seed=12)
    for dtype in (torch.float16, torch.bfloat16, torch.float64):
        g = random_scores(3, 2, 8, seed=13).to(dtype).requires_grad_(True)
        final_scores(x, options, guidance=g).sum().backward()
        assert g.grad.dtype == dtype


def test_guidance_gradient_reaches_a_model():
    torch.manual_seed(0)
    value = nn.Linear(8, 3 * 16)
    h = torch.randn(4, 8)
    guide = value(h).view(4, 3, 16)
    x = random_log_probs(4, 3, 16, seed=14)
    loss = -final_scores(x, BeamOptions(beam_size=3), guidance=guide, guidance_scale=0.3)[0]
    loss.backward()
    assert value.weight.grad is not None and value.weight.grad.abs().sum() > 0


# ---------------------------------------------------------------------------
# beam_search(guidance_fn=...)
# ---------------------------------------------------------------------------


class TinyGuideLM(nn.Module):
    """A GRU language model with a token-level value head over the same hidden state."""

    def __init__(self, vocab: int = 13, hidden: int = 16, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        self.embed = nn.Embedding(vocab + 1, hidden)  # the last id is BOS
        self.gru = nn.GRUCell(hidden, hidden)
        self.out = nn.Linear(hidden, vocab)
        self.value = nn.Linear(hidden, vocab)
        self.bos = vocab

    def rows(self, sequences: torch.Tensor):
        """Next-token log-probabilities and guidance scores for ``[B, K, t]`` prefixes."""
        B, K, t = sequences.shape
        h = torch.zeros(B * K, self.gru.hidden_size, dtype=self.out.weight.dtype)
        tokens = sequences.reshape(B * K, t).clamp(min=0)
        h = self.gru(self.embed(torch.full((B * K,), self.bos)), h)
        for i in range(t):
            h = self.gru(self.embed(tokens[:, i]), h)
        return self.out(h).log_softmax(-1).view(B, K, -1), self.value(h).view(B, K, -1)

    def callbacks(self):
        """A step function and a guidance function sharing one forward pass."""
        saved = {}

        def step(beams):
            log_probs, guide = self.rows(beams.sequences)
            saved["guide"] = guide
            return log_probs

        def guidance(beams):
            return saved["guide"]

        return step, guidance


def test_beam_search_guidance_fn_matches_search_on_the_stacked_rows():
    options = BeamOptions(beam_size=3, eos_token=0, min_length=2, length_penalty_alpha=0.6)
    model = TinyGuideLM()
    states, lm_rows, guide_rows, saved = [], [], [], {}

    def step(beams):
        states.append(beams)
        log_probs, guide = model.rows(beams.sequences)
        lm_rows.append(log_probs.detach())
        guide_rows.append(guide.detach())
        saved["guide"] = guide
        return log_probs

    def guidance(beams):
        # The guidance is called after the step with the same state object.
        assert beams is states[-1]
        return saved["guide"]

    result = beam_search(step, options, max_steps=6, batch_size=2, guidance_fn=guidance, guidance_scale=0.7)
    steps = len(states)
    assert [s.step for s in states] == list(range(steps))
    assert result.step_log_probs and len(result.step_log_probs) == steps

    expected = search(torch.stack(lm_rows, 1), options, guidance=torch.stack(guide_rows, 1), guidance_scale=0.7)
    for name in ("scores", "sequences", "lengths", "raw_scores"):
        assert torch.equal(getattr(result, name), getattr(expected, name)), name
    for name in expected.trace._fields:
        assert torch.equal(getattr(result.trace, name), getattr(expected.trace, name)), name
    for a, b in zip(result.step_log_probs, expected.step_log_probs, strict=True):
        assert torch.equal(a, b)
    # The kept rows are the guided ones the search ranked, and the trace came from them.
    stacked = torch.stack([lp + 0.7 * g for lp, g in zip(lm_rows, guide_rows, strict=True)], 1)
    assert torch.equal(torch.stack(result.step_log_probs, 1), stacked)
    assert torch.equal(decode(stacked, options).tokens, result.trace.tokens)


def test_beam_search_guidance_fn_gradient_matches_the_stacked_search():
    options = BeamOptions(beam_size=3, eos_token=0, min_length=2, length_penalty_alpha=0.6)
    model = TinyGuideLM(seed=3)
    step, guidance = model.callbacks()
    prefixes = []

    def recording_step(beams):
        prefixes.append(beams.sequences.detach().clone())
        return step(beams)

    result = beam_search(recording_step, options, max_steps=6, batch_size=2, guidance_fn=guidance, guidance_scale=0.6)
    weights = torch.linspace(-1.0, 1.0, result.scores.shape[1])
    (result.scores * weights).sum().backward()
    grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}

    # The same graph rebuilt from the rows of the stacked search.
    model_b = TinyGuideLM(seed=3)
    lps, guides = [], []
    for sequence in prefixes:
        log_probs, guide = model_b.rows(sequence)
        lps.append(log_probs)
        guides.append(guide)
    expected = search(torch.stack(lps, 1), options, guidance=torch.stack(guides, 1), guidance_scale=0.6)
    (expected.scores * weights).sum().backward()
    assert grads
    for name, p in model_b.named_parameters():
        assert torch.equal(p.grad, grads[name]), name


def test_beam_search_guidance_fn_validation():
    options = BeamOptions(beam_size=2, eos_token=0)
    step, _ = TinyGuideLM().callbacks()

    def constant(value):
        return lambda beams: value

    with pytest.raises(TypeError, match="callable"):
        beam_search(step, options, max_steps=2, batch_size=1, guidance_fn=3)
    with pytest.raises(TypeError, match="floating-point"):
        beam_search(
            step, options, max_steps=2, batch_size=1, guidance_fn=constant(torch.zeros(1, 2, 13, dtype=torch.long))
        )
    with pytest.raises(TypeError, match="floating-point"):
        beam_search(
            step, options, max_steps=2, batch_size=1, guidance_fn=constant(torch.zeros(1, 2, 13, dtype=torch.int32))
        )
    with pytest.raises(ValueError, match=r"guidance_fn must return \[B, K, V\]"):
        beam_search(step, options, max_steps=2, batch_size=1, guidance_fn=constant(torch.zeros(1, 3, 13)))
    with pytest.raises(ValueError, match="guidance_fn must return"):
        beam_search(step, options, max_steps=2, batch_size=1, guidance_fn=lambda beams: torch.zeros(1, 2, 12))
    with pytest.raises(ValueError, match="device"):
        beam_search(
            step, options, max_steps=2, batch_size=1, guidance_fn=constant(torch.zeros(1, 2, 13, device="meta"))
        )
    with pytest.raises(ValueError, match="guidance_scale"):
        beam_search(step, options, max_steps=2, batch_size=1, guidance_scale=2.0)
    with pytest.raises(ValueError, match="rescore_fn"):
        beam_search(
            step,
            options,
            max_steps=2,
            batch_size=1,
            rescore_fn=lambda sequences, lengths: torch.zeros(1, 2, 4),
            guidance_fn=lambda beams: torch.zeros(1, 2, 13),
        )


def test_beam_search_guidance_fn_works_under_no_grad():
    options = BeamOptions(beam_size=3, eos_token=0, length_penalty_alpha=0.6)
    model = TinyGuideLM(seed=4)
    step, guidance = model.callbacks()
    with torch.no_grad():
        result = beam_search(step, options, max_steps=5, batch_size=2, guidance_fn=guidance, guidance_scale=0.5)
    assert result.scores.shape == (2, 3)
    assert torch.isfinite(result.scores).all()
    assert result.sequences.shape == (2, 3, 5)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def test_guidance_input_validation():
    options = BeamOptions(beam_size=2)
    x = random_log_probs(3, 5, 2, 8, seed=15)
    for call in (
        lambda **kw: final_scores(x, options, **kw),
        lambda **kw: decode(x, options, **kw),
        lambda **kw: search(x, options, **kw),
    ):
        with pytest.raises(ValueError, match="guidance is added to log-probabilities"):
            call(from_logits=True, guidance=torch.empty_like(x), guidance_scale=0.5)
        with pytest.raises(ValueError, match="same shape"):
            call(guidance=torch.empty(3, 5, 2, 7))
        with pytest.raises(TypeError, match="floating-point"):
            call(guidance=torch.zeros(3, 5, 2, 8, dtype=torch.long))
        with pytest.raises(TypeError, match="torch.Tensor"):
            call(guidance=torch.zeros(3, 5, 2, 8).tolist())
        with pytest.raises(ValueError, match="device"):
            call(guidance=torch.empty(3, 5, 2, 8, device="meta"))
        with pytest.raises(ValueError, match="guidance_scale"):
            call(guidance_scale=2.0)


def test_guidance_works_with_steps_and_ties():
    options = BeamOptions(beam_size=3, eos_token=1, min_length=1)
    B, T, K, V = 2, 5, 3, 7
    x = torch.zeros(B, T, K, V)  # every candidate ties: guidance decides alone
    g = random_scores(B, T, K, V, seed=17)
    assert torch.equal(final_scores(x, options, guidance=g, guidance_scale=2.0), final_scores(2.0 * g, options))
    result = search(x, options, guidance=g, guidance_scale=2.0)
    assert torch.equal(result.trace.tokens, decode(2.0 * g, options).tokens)


# ---------------------------------------------------------------------------
# The rest of the library reads the guided rows
# ---------------------------------------------------------------------------


def test_estimators_and_losses_use_the_guided_rows():
    options = BeamOptions(beam_size=3, eos_token=2, length_penalty_alpha=0.6)
    x = random_log_probs(2, 5, 3, 9, seed=18)
    g = random_scores(2, 5, 3, 9, seed=19)
    z = x + 0.5 * g
    result, reference = search(x, options, guidance=g, guidance_scale=0.5), search(z, options)

    assert torch.equal(estimators.path_scores(result, options), reference.trace.scores)
    got, expected = (
        estimators.relaxed_topk(result, options, pool_multiplier=2),
        estimators.relaxed_topk(reference, options, pool_multiplier=2),
    )
    for name in expected._fields:
        assert torch.allclose(getattr(got, name).float(), getattr(expected, name).float(), atol=0, rtol=0), name
    costs = torch.rand(2, 3, generator=torch.Generator().manual_seed(20))
    assert torch.equal(losses.minimum_risk(result, costs), losses.minimum_risk(reference, costs))


# ---------------------------------------------------------------------------
# A good PyTorch citizen
# ---------------------------------------------------------------------------


def test_guidance_with_fake_tensors():
    from torch._subclasses.fake_tensor import FakeTensorMode

    options = BeamOptions(beam_size=3, eos_token=2, length_penalty_alpha=0.6)
    with FakeTensorMode():
        x = torch.empty(2, 5, 3, 11)
        g = torch.empty(2, 5, 3, 11)
        out = final_scores(x, options, guidance=g, guidance_scale=0.5)
        assert out.shape == (2, 3)
        trace = decode(x, options, guidance=g, guidance_scale=0.5)
        assert trace.final_scores.shape == (2, 3) and trace.tokens.dtype == torch.int64
        result = search(x, options, guidance=g, guidance_scale=0.5)
        assert result.scores.shape == (2, 3)


def test_guidance_under_torch_compile_with_fullgraph():
    options = BeamOptions(beam_size=3, eos_token=2, length_penalty_alpha=0.6)
    x = random_log_probs(2, 5, 3, 11, seed=21)
    g = random_scores(2, 5, 3, 11, seed=22)
    weights = torch.tensor([1.0, -0.5, 0.25])

    def loss(y, u):
        return (final_scores(y, options, guidance=u, guidance_scale=0.4) * weights).sum()

    compiled = torch.compile(loss, fullgraph=True, backend="aot_eager")
    a, b = x.clone().requires_grad_(True), g.clone().requires_grad_(True)
    c, d = x.clone().requires_grad_(True), g.clone().requires_grad_(True)
    loss(a, b).backward()
    compiled(c, d).backward()
    assert torch.equal(a.grad, c.grad) and torch.equal(b.grad, d.grad)
    assert torch.equal(loss(x, g), compiled(x, g))


def test_guidance_under_torch_func_and_vmap():
    options = BeamOptions(beam_size=3, eos_token=2, length_penalty_alpha=0.6)
    x = random_log_probs(2, 5, 3, 11, seed=23)
    g = random_scores(2, 5, 3, 11, seed=24)
    weights = torch.tensor([1.0, -0.5, 0.25])

    gr = g.clone().requires_grad_(True)
    (final_scores(x, options, guidance=gr, guidance_scale=0.3) * weights).sum().backward()
    analytic = torch.func.grad(lambda u: (final_scores(x, options, guidance=u, guidance_scale=0.3) * weights).sum())(g)
    assert torch.equal(analytic, gr.grad)

    gs = torch.stack([g, g * 0.5, -g])  # [N, B, T, K, V]
    vmapped = torch.vmap(lambda u: final_scores(x, options, guidance=u, guidance_scale=0.3))(gs)
    for i in range(gs.shape[0]):
        assert torch.equal(vmapped[i], final_scores(x, options, guidance=gs[i], guidance_scale=0.3))


def test_guided_search_under_torch_compile():
    options = BeamOptions(beam_size=3, eos_token=2, length_penalty_alpha=0.6)
    x = random_log_probs(2, 5, 3, 11, seed=25)
    g = random_scores(2, 5, 3, 11, seed=26)
    result = torch.compile(
        lambda y, u: beamgrad.search(y, options, guidance=u, guidance_scale=0.5), fullgraph=True, backend="aot_eager"
    )(x, g)
    reference = beamgrad.search(x, options, guidance=g, guidance_scale=0.5)
    assert torch.equal(result.scores, reference.scores) and torch.equal(result.sequences, reference.sequences)
    assert torch.equal(torch.stack(result.step_log_probs, 1), torch.stack(reference.step_log_probs, 1))
