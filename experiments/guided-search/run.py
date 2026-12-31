# SPDX-License-Identifier: MIT
"""Value-guided decoding on a synthetic task: mod-11 addition from a weak LM.

Runs every seed of the protocol in README.md: trains a small GRU language model
on 200 examples of ``c = (a + b) mod 11`` and a token-level value model on
outcome labels for every (prompt, candidate) pair, then compares beam search
with and without its guidance. Writes the per-seed accuracy table as JSON.

    python experiments/guided-search/run.py --seeds 8
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import torch
from torch import nn

import beamgrad

M = 11  # digits 0..10
V = M + 1  # and EOS
EOS = M
BOS = V
HIDDEN = 32
SCALES = (0.0, 0.5, 1.0, 2.0, 4.0)


def grid():
    """All 121 prompts (a, b) and their answers c = (a + b) mod 11."""
    a = torch.arange(M).repeat_interleave(M)
    b = torch.arange(M).repeat(M)
    return torch.stack([a, b], 1), (a + b) % M


class LM(nn.Module):
    """A GRU language model: reads (a, b), emits c then EOS."""

    def __init__(self, hidden: int = HIDDEN):
        super().__init__()
        self.embed = nn.Embedding(V + 1, hidden)  # digits, EOS, BOS
        self.cell = nn.GRUCell(hidden, hidden)
        self.out = nn.Linear(hidden, V)
        self.hidden = hidden

    def state(self, prompt: torch.Tensor) -> torch.Tensor:
        """Hidden state after BOS, a, b: [N, H]."""
        h = torch.zeros(prompt.shape[0], self.hidden)
        h = self.cell(self.embed(torch.full((prompt.shape[0],), BOS)), h)
        for i in range(prompt.shape[1]):
            h = self.cell(self.embed(prompt[:, i]), h)
        return h

    def log_probs(self, prompt: torch.Tensor) -> torch.Tensor:
        return self.out(self.state(prompt)).log_softmax(-1)


class Value(nn.Module):
    """Token-level value model: reads the prompt and prefix, scores every next token."""

    def __init__(self, hidden: int = HIDDEN):
        super().__init__()
        self.embed = nn.Embedding(V + 1, hidden)  # digits, EOS, BOS
        self.cell = nn.GRUCell(hidden, hidden)
        self.head = nn.Linear(hidden, 1)
        self.hidden = hidden

    def prefix_state(self, prompt: torch.Tensor, prefix: torch.Tensor) -> torch.Tensor:
        h = torch.zeros(prompt.shape[0], self.hidden)
        h = self.cell(self.embed(torch.full((prompt.shape[0],), BOS)), h)
        for i in range(prompt.shape[1]):
            h = self.cell(self.embed(prompt[:, i]), h)
        for i in range(prefix.shape[1]):
            h = self.cell(self.embed(prefix[:, i].clamp(min=0)), h)
        return h

    def logits(self, prompt: torch.Tensor, prefix: torch.Tensor) -> torch.Tensor:
        """[N, V] value logits, one per candidate next token."""
        h = self.prefix_state(prompt, prefix)
        rows = []
        for v in range(V):  # one GRU step per candidate token
            hv = self.cell(self.embed.weight[v].expand(h.shape[0], -1), h)
            rows.append(self.head(hv).squeeze(-1))
        return torch.stack(rows, 1)


def train_lm(seed: int, n: int = 200, steps: int = 350, lr: float = 0.02) -> LM:
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    a = torch.randint(0, M, (n,), generator=rng)
    b = torch.randint(0, M, (n,), generator=rng)
    prompt = torch.stack([a, b], 1)
    target = (a + b) % M
    eos = torch.full((n,), EOS)
    model = LM()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        h = model.state(prompt)
        probs = model.out(h).log_softmax(-1)
        loss_c = -probs.gather(1, target[:, None]).squeeze(1)
        h2 = model.cell(model.embed(target), h)
        pe = model.out(h2).log_softmax(-1)
        loss_eos = -pe.gather(1, eos[:, None]).squeeze(1)
        loss = (loss_c + 0.2 * loss_eos).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model


def train_value(prompts: torch.Tensor, seed: int, steps: int = 800, lr: float = 0.01) -> Value:
    """Outcome labels for every (prompt, candidate digit): c == (a + b) mod 11."""
    torch.manual_seed(seed)
    n = prompts.shape[0] * M
    prompt = prompts.repeat_interleave(M, 0)
    c = torch.arange(M).repeat(prompts.shape[0])
    label = (c == ((prompts[:, 0] + prompts[:, 1]) % M).repeat_interleave(M)).float()
    empty = torch.zeros(n, 0, dtype=torch.long)
    model = Value()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for k in range(steps):
        rng = torch.Generator().manual_seed(seed * 100_000 + k)
        index = torch.randint(0, n, (256,), generator=rng)
        logits = model.logits(prompt[index], empty[index]).gather(1, c[index, None]).squeeze(1)
        loss = nn.functional.binary_cross_entropy_with_logits(logits, label[index])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model


def make_step(lm: LM, prompts: torch.Tensor):
    """The LM's rows for beam search: the prompt conditions each example."""

    def step(beams: beamgrad.BeamState) -> torch.Tensor:
        B, K, t = beams.sequences.shape
        N = B * K
        prompt = prompts.repeat_interleave(K, 0)
        h = torch.zeros(N, lm.hidden)
        h = lm.cell(lm.embed(torch.full((N,), BOS)), h)
        for i in range(prompt.shape[1]):
            h = lm.cell(lm.embed(prompt[:, i]), h)
        tokens = beams.sequences.reshape(N, t).clamp(min=0)
        for i in range(t):
            h = lm.cell(lm.embed(tokens[:, i]), h)
        return lm.out(h).log_softmax(-1).view(B, K, -1)

    return step


def make_guidance(value: Value, prompts: torch.Tensor):
    """log sigmoid of the value model's score for each candidate answer digit."""

    def guidance(beams: beamgrad.BeamState) -> torch.Tensor:
        B, K, t = beams.sequences.shape
        if t > 0:  # the answer is the first token: no guidance for the EOS step
            return torch.zeros(B, K, V)
        prompt = prompts.repeat_interleave(K, 0)
        logits = value.logits(prompt, beams.sequences.reshape(B * K, t))
        return torch.nn.functional.logsigmoid(logits).view(B, K, V)

    return guidance


def accuracy(result: beamgrad.BeamSearchResult, truth: torch.Tensor) -> float:
    best = result.sequences[:, 0]  # [B, 2]
    ok = (best[:, 0] == truth) & (best[:, 1] == EOS)
    return float(ok.float().mean())


def run_seed(prompts: torch.Tensor, truth: torch.Tensor, seed: int) -> dict:
    lm = train_lm(seed)
    value = train_value(prompts, seed)
    options = beamgrad.BeamOptions(beam_size=4, eos_token=EOS, min_length=2)
    with torch.no_grad():
        greedy = accuracy_from_argmax(lm.log_probs(prompts)[:, :M].argmax(-1), truth)
        value_alone = accuracy_from_argmax(
            value.logits(prompts, torch.zeros(len(prompts), 0, dtype=torch.long))[:, :M].argmax(-1), truth
        )
        row = {"seed": seed, "lm_greedy": greedy, "value_alone": value_alone}
        for scale in SCALES:
            guided = scale > 0
            result = beamgrad.beam_search(
                make_step(lm, prompts),
                options,
                max_steps=2,
                batch_size=prompts.shape[0],
                guidance_fn=make_guidance(value, prompts) if guided else None,
                guidance_scale=scale if guided else 1.0,
            )
            row[f"beam_{scale:g}"] = accuracy(result, truth)
    return row


def accuracy_from_argmax(pred: torch.Tensor, truth: torch.Tensor) -> float:
    return float((pred == truth).float().mean())


def summarize(rows: list[dict]) -> dict:
    keys = [k for k in rows[0] if k != "seed"]
    summary = {}
    for key in keys:
        values = [row[key] for row in rows]
        summary[key] = {
            "mean": statistics.fmean(values),
            "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        }
    base = [row["beam_0"] for row in rows]
    for scale in SCALES[1:]:
        gains = [row[f"beam_{scale:g}"] - b for row, b in zip(rows, base, strict=True)]
        summary[f"beam_{scale:g}"]["wins_vs_beam_0"] = sum(g > 0 for g in gains)
        summary[f"beam_{scale:g}"]["mean_gain_vs_beam_0"] = statistics.fmean(gains)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("results") / "results.json")
    args = parser.parse_args()
    torch.set_num_threads(1)  # tiny tensors: one thread is faster than four
    prompts, truth = grid()
    rows = []
    for seed in range(args.seeds):
        row = run_seed(prompts, truth, seed)
        rows.append(row)
        cells = "  ".join(f"{k}={row[k]:.3f}" for k in row if k != "seed")
        print(f"seed {seed}: {cells}", flush=True)
    summary = summarize(rows)
    print("\nmean ± std over", len(rows), "seeds:")
    for key, stats in summary.items():
        extra = ""
        if "wins_vs_beam_0" in stats:
            wins = f"{stats['wins_vs_beam_0']}/{len(rows)}"
            extra = f"  (wins vs beam_0: {wins}, mean gain {stats['mean_gain_vs_beam_0']:+.3f})"
        print(f"{key:>12}: {stats['mean']:.4f} ± {stats['std']:.4f}{extra}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"rows": rows, "summary": summary}, indent=2) + "\n")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
