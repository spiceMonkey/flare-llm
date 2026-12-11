from dataclasses import dataclass, field
from typing import Optional, Tuple


@dataclass
class MemoryPlacementSpec:
    """Per-data-class memory tier placement (sram.md §1.3).

    Each field selects the tier that holds the corresponding data class:
      - "auto": greedy fastest-first — fill faster tiers first, spill to
        slower tiers when capacity is exhausted (sram.md §1.3 first policy).
      - "<tier_name>": pin this data class to the named tier (must match a
        `MemoryTierSpec.name` on the device); CapacityError if it doesn't fit
        (sram.md §1.3 second policy — d-Matrix Aviator-style mode toggle).

    `auto_priority` controls the greedy tiebreaker when **both** fields are
    "auto": which class claims the fastest tier first. Default "weights"
    matches the convention that weights are a stable size for a given
    deployment and should pin to the fast tier. Set "kv" to flip the order
    when KV-bound workloads (long context, large batch) want SRAM-resident
    KV at the cost of spilling weights. Inert when either class is
    explicitly pinned.

    Defaults are "auto" / "auto" / "weights", which on a single-tier device
    collapses to the legacy "everything on HBM" behavior — bitwise identical
    to pre-PR2 `t_mem = T_step / BW_mem`.
    """

    weights_tier: str = "auto"   # tier name or "auto"
    kv_tier: str = "auto"        # tier name or "auto"
    auto_priority: str = "weights"  # "weights" or "kv"


@dataclass
class TuningSpec:
    """
    Workload knobs and chip-side calibration curves. Orthogonal to:
      - ModelSpec (architecture)
      - SystemSpec (hardware + per-tier eta)
      - PartitionSpec (sharding)
      - FrameworkSpec (SW-stack runtime: host overhead, collective algos,
                       MLA mode, MoE A2A pattern, etc.)
    """
    # Scenario sequence length
    S_decode: int = 2048

    # Batch size for decode phase (B=1 is single-request decode)
    B_decode: int = 1

    # Prefill parameters (used by PrefillCalculator)
    S_input: int = 0            # prefill sequence length (0 = decode only)
    B_prefill: int = 1          # number of requests batched in prefill
    chunk_size: int = 0         # chunked prefill C (0 = no chunking)

    # ── Framework-axis fields moved to FrameworkSpec ───────────────────
    # The following fields used to live here; they are now on FrameworkSpec:
    #   Phase B (mla(stage 5/framework-spec phase B)):
    #     - c_seq_us (renamed from t_serving_per_seq_us)
    #     - kernel_launch_us, kernels_per_layer_compute,
    #       kernels_per_collective_call, kernels_per_pp_hop
    #     - kernel_overlap_factor
    #     - moe_a2a_pattern, mla_mode, inc_enabled
    #   Phase E:
    #     - tp_algorithm_decode / tp_algorithm_prefill
    #     - ep_algorithm_decode / ep_algorithm_prefill
    #     - tp_algorithm / ep_algorithm (legacy single-knob aliases — DROPPED)
    #     - torus_algorithm
    #     - n_TP_collectives / n_EP_collectives / n_SP_collectives
    #     - overlap_factor → renamed comm_overlap_factor (ρ_comm; mirrors
    #       kernel_overlap_factor on the SW-vs-GPU side)
    #   Phase F (chip-side calibration curves):
    #     - tensor_core_efficiency (η_TC(mb) curve) → DeviceSpec
    #     - bw_efficiency (η_β(B) curve) → DeviceSpec
    # See FrameworkSpec docstring + database/framework/ for stack JSONs.
    # See SystemSpec.DeviceSpec for chip-side static + dynamic deflators.
    # Loader rejects legacy tuner JSONs that still set these fields with
    # a clear migration hint pointing at the right destination spec.

    # Per-data-class memory tier placement (sram.md §1.3). Defaults are
    # "auto"/"auto" — greedy fastest-first, which collapses to legacy
    # behavior on single-tier devices. New multi-tier devices may pin
    # weights or KV to a named tier (e.g. d-Matrix Capacity Mode pins
    # weights to "lpddr5" to free SRAM for larger batch / context).
    placement: MemoryPlacementSpec = field(default_factory=MemoryPlacementSpec)

    # ── Speculative decoding (decode.md §8; core/speculative_model.py) ──
    # A drafter proposes `n_tok_draft` tokens per sequence, the model checks
    # them in one verify pass over `n_tok_draft + 1` query tokens, and keeps
    # the drafted tokens up to the first rejection plus one of its own.
    #
    # spec_method — the on / off switch and the drafter:
    #   "none"   off (default); n_tok_draft and p_accept are ignored.
    #   "mtp"    multi-token-prediction module shipped with the model
    #            (DeepSeek-V3 / R1, GLM-5, Qwen3.5): one model-shaped layer
    #            plus the shared output head, run once per drafted token.
    #   "eagle"  a separately trained one-layer drafter on the model's
    #            hidden states: the same cost shape as "mtp".
    #   "medusa" extra output heads that draft every position in one pass:
    #            no layer, one head per drafted token.
    #   "ngram"  drafts looked up in the prompt or the output so far: no
    #            model work.
    # The methods differ only in the draft cost; the verify pass and the
    # acceptance model are the same for all of them.
    # n_tok_draft — drafted tokens per step (>= 1 when speculation is on).
    # p_accept — probability that a drafted token is accepted, given that
    #            the tokens before it were (in [0, 1]; workload dependent),
    #            the same at every depth.
    # spec_accept_rates — the same probability per depth (draft 1, 2, ...);
    #            overrides p_accept, and a list shorter than the chain repeats
    #            its last value. Acceptance usually falls with depth;
    #            `accept_rates_from_lengths` converts a measured
    #            acceptance-length curve into this list.
    # Optional overrides of the method's draft cost:
    # spec_draft_layers — model-equivalent layers per draft pass.
    # spec_draft_head — output-head passes per drafted token, as a fraction
    #            of the model's output head (below 1 for a drafter with a
    #            reduced vocabulary).
    # spec_verify_tokens — query tokens per sequence in the verify pass when
    #            drafts form a tree (default n_tok_draft + 1, a chain).
    spec_method: str = "none"
    n_tok_draft: int = 0
    p_accept: float = 0.0
    spec_accept_rates: Optional[Tuple[float, ...]] = None
    spec_draft_layers: Optional[float] = None
    spec_draft_head: Optional[float] = None
    spec_verify_tokens: Optional[int] = None

