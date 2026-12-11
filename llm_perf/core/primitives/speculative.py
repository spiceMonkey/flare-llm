"""Speculative decoding: drafter shapes and the acceptance model (decode.md §8).

Speculative decoding is one mechanism with several drafters. Each step:

  1. a drafter proposes `n_draft` tokens per sequence;
  2. the model runs one verify pass over `n_verify` query tokens per sequence
     (`n_draft + 1` for a chain of drafts: the drafts plus the position after
     them);
  3. the drafted tokens are kept up to the first rejection, plus one token
     sampled by the model, so a step emits between 1 and `n_draft + 1`
     tokens.

The verify pass and the acceptance model are the same for every drafter.
What differs is the draft cost, written here as a `DraftShape`: how many
model-equivalent layers a draft pass runs, how many output-head passes a
drafted token needs, and whether one draft pass is run per drafted token
(a chain: MTP, EAGLE) or one pass drafts every position (Medusa).

This module is pure: presets, validation and the expected token count. The
step time is composed in `core/speculative_model.py`.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple


@dataclass(frozen=True)
class DraftShape:
    """Draft cost of one drafter, in units of the model's own work.

    layers    — model-equivalent layers per draft pass (the MTP module is a
                transformer block of the model's shape; an EAGLE drafter is
                one decoder layer).
    head      — output-head passes per drafted token, as a fraction of the
                model's head (below 1 for a reduced draft vocabulary).
    chained   — True: one draft pass per drafted token, each waiting for the
                previous one. False: one pass drafts every position.
    own_heads — True when the drafter holds its own head weights (Medusa)
                instead of sharing the model's output head.
    """

    layers: float
    head: float
    chained: bool
    own_heads: bool


SPEC_METHODS: dict[str, DraftShape] = {
    # DeepSeek-V3 report §2.2: an MTP module is a shared embedding, a
    # projection, one transformer block and the shared output head.
    "mtp": DraftShape(layers=1.0, head=1.0, chained=True, own_heads=False),
    # EAGLE (arXiv:2401.15077): one decoder layer on the model's features,
    # with the model's output head.
    "eagle": DraftShape(layers=1.0, head=1.0, chained=True, own_heads=False),
    # Medusa (arXiv:2401.10774): one extra head per drafted position, all
    # evaluated on the last hidden state in one pass.
    "medusa": DraftShape(layers=0.0, head=1.0, chained=False, own_heads=True),
    # Prompt or n-gram lookup: no model work.
    "ngram": DraftShape(layers=0.0, head=0.0, chained=True, own_heads=False),
}


@dataclass(frozen=True)
class DraftPlan:
    """The resolved speculative setting of a run."""

    method: str
    n_draft: int          # drafted tokens per sequence per step
    n_verify: int         # query tokens per sequence in the verify pass
    p_accept: float       # the scalar acceptance the tuner gave (reported; `rates` is what is used)
    rates: Tuple[float, ...]   # acceptance of draft d given drafts 1..d-1 were accepted, d = 1..n_draft
    layers: float         # model-equivalent layers per draft pass
    head: float           # head passes per drafted token
    chained: bool
    own_heads: bool

    @property
    def draft_passes(self) -> int:
        """Sequential draft passes per step."""
        return self.n_draft if self.chained else 1

    @property
    def layer_passes(self) -> float:
        """Model-equivalent layer passes per step, over all draft passes."""
        return self.draft_passes * self.layers

    @property
    def head_passes(self) -> float:
        """Output-head passes per step (one per drafted token, scaled by `head`)."""
        return self.n_draft * self.head

    @property
    def held_layers(self) -> float:
        """Layers whose weights and cache the drafter keeps on each device."""
        return self.layers

    @property
    def held_heads(self) -> float:
        """Extra output heads the drafter keeps (0 when it shares the model's)."""
        return self.n_draft * self.head if self.own_heads else 0.0

    @property
    def tokens_per_step(self) -> float:
        return expected_tokens(self.rates)


def speculation_on(tuner) -> bool:
    """True when the tuner turns speculative decoding on."""
    return str(getattr(tuner, "spec_method", "none") or "none").lower() != "none"


def expected_tokens_per_step(n_draft: int, p_accept: float) -> float:
    """Expected tokens a step emits for a chain of `n_draft` drafts.

    Draft `d` is kept only if drafts 1..d are all accepted, so with a
    per-token acceptance `p` the expected number kept is the truncated
    geometric sum p + p² + ... + pⁿ, and the model adds one token of its
    own (the i.i.d. acceptance form of Leviathan et al., arXiv:2211.17192):

        N = 1 + Σ_{d=1..n} p^d = (1 − p^(n+1)) / (1 − p)
    """
    n = max(0, int(n_draft))
    p = min(1.0, max(0.0, float(p_accept)))
    if n == 0 or p == 0.0:
        return 1.0
    if p == 1.0:
        return float(n + 1)
    return 1.0 + p * (1.0 - p ** n) / (1.0 - p)


def expected_tokens(rates: Sequence[float]) -> float:
    """Expected tokens a step emits, from per-depth acceptance rates.

    `rates[d-1]` is the probability that draft d is accepted given that
    drafts 1..d-1 were. Draft d is kept with probability r_1 · ... · r_d, so

        N = 1 + Σ_d Π_{j<=d} r_j

    A single rate repeated n times gives `expected_tokens_per_step(n, p)`.
    Acceptance usually falls with depth (a drafter trained for the next
    token is reused for later ones), which a per-depth list captures.
    """
    n, kept = 1.0, 1.0
    for r in rates:
        kept *= min(1.0, max(0.0, float(r)))
        n += kept
    return n


def accept_rates_from_lengths(lengths: Sequence[float]) -> Tuple[float, ...]:
    """Per-depth acceptance rates from a measured acceptance-length curve.

    `lengths[i]` is the mean tokens per step measured with i + 1 drafted
    tokens (the acceptance length, AL, which counts the model's own token).
    The first d drafts of a chain do not depend on how many drafts follow,
    so AL(n) − AL(n−1) is the probability that draft n is kept, and the
    ratio of consecutive increments is the conditional rate. AL(0) = 1.
    Increments are clamped at zero (measurement noise at large depths).
    """
    prev_len, prev_kept, rates = 1.0, 1.0, []
    for al in lengths:
        kept = max(0.0, float(al) - prev_len)
        kept = min(kept, prev_kept)
        rates.append(kept / prev_kept if prev_kept > 0 else 0.0)
        prev_len, prev_kept = prev_len + kept, kept
    return tuple(rates)


def draft_plan(tuner) -> Optional[DraftPlan]:
    """Resolve the tuner's speculative settings, or None when speculation is off.

    Raises ValueError on an unknown method, on speculation turned on with
    no drafted tokens, on an acceptance outside [0, 1], on a negative draft
    cost, or on a verify pass shorter than the chain it checks. Warns when
    drafted tokens are set but `spec_method` leaves speculation off.
    """
    method = str(getattr(tuner, "spec_method", "none") or "none").lower()
    n_draft = int(getattr(tuner, "n_tok_draft", 0) or 0)
    if method == "none":
        if n_draft > 0:
            warnings.warn(
                f"n_tok_draft={n_draft} is ignored: speculative decoding is off (spec_method='none'). "
                f"Set spec_method to one of {sorted(SPEC_METHODS)} to turn it on.",
                UserWarning, stacklevel=3,
            )
        return None
    if method not in SPEC_METHODS:
        raise ValueError(f"spec_method={method!r} is not one of 'none', {', '.join(repr(m) for m in sorted(SPEC_METHODS))}")
    if n_draft < 1:
        raise ValueError(f"spec_method={method!r} needs n_tok_draft >= 1 (got {n_draft})")
    p = float(getattr(tuner, "p_accept", 0.0))
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"p_accept must be in [0, 1] (got {p})")
    given = getattr(tuner, "spec_accept_rates", None)
    if given is not None:
        given = tuple(float(r) for r in given)
        if not given or any(not 0.0 <= r <= 1.0 for r in given):
            raise ValueError(f"spec_accept_rates must be a non-empty list of values in [0, 1] (got {given})")
        # A list shorter than the chain repeats its last rate.
        rates = tuple(given[d] if d < len(given) else given[-1] for d in range(n_draft))
    else:
        rates = (p,) * n_draft
    shape = SPEC_METHODS[method]
    layers = shape.layers if getattr(tuner, "spec_draft_layers", None) is None else float(tuner.spec_draft_layers)
    head = shape.head if getattr(tuner, "spec_draft_head", None) is None else float(tuner.spec_draft_head)
    if layers < 0 or head < 0:
        raise ValueError(f"draft cost must be non-negative (spec_draft_layers={layers}, spec_draft_head={head})")
    n_verify = n_draft + 1 if getattr(tuner, "spec_verify_tokens", None) is None else int(tuner.spec_verify_tokens)
    if n_verify < n_draft + 1:
        raise ValueError(f"spec_verify_tokens={n_verify} is shorter than the {n_draft + 1} tokens a chain of {n_draft} drafts needs")
    return DraftPlan(method=method, n_draft=n_draft, n_verify=n_verify, p_accept=p, rates=rates,
                     layers=layers, head=head, chained=shape.chained, own_heads=shape.own_heads)
