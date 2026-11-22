"""Partition enumeration helper for sweep notebooks.

Centralises the practical (PP, TP, EP, SP) constraints used across the
`notebooks/pareto_*` and `notebooks/ttft_*` sweeps so callers do not
re-derive them inline.

Constraints applied (all must hold):
  - pp * tp * ep * sp <= num_devices
  - pp <= pp_max  (default 32; the typical production cap where deeper
    PP starts running into per-token-latency / TTFT / microbatch-floor headwinds)
  - tp <= n_kv  (each TP rank must hold ≥ 1 KV head)
  - tp <= n_experts and ep <= n_experts  (MoE only — sharding cannot
    exceed expert count)
  - tp * ep <= scale_up_domain  (avoid crossing the rack-local NVLink /
    NVL boundary for collective traffic)

For dense models (no MoE), `ep_max = 1` and the n_experts caps on TP/EP
are inert — the n_kv cap on TP still applies.
"""

from typing import List, Optional

from ..specs.model_spec import LlmModelSpec
from ..specs.partition_spec import PartitionSpec
from ..specs.system_spec import SystemSpec


_DEFAULT_PP_LADDER = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 16, 20, 24, 30, 32, 40, 60]
_DEFAULT_SP_LADDER = [1, 2, 4, 8, 16, 32, 64]


def _power_of_2_ladder(max_val: int) -> List[int]:
    """Powers-of-2 ladder up to and including max_val (≥ 1)."""
    if max_val < 1:
        return [1]
    out = [1]
    n = 2
    while n <= max_val:
        out.append(n)
        n *= 2
    return out


def scale_up_domain_size(
    system: SystemSpec,
    role: str = "TP",
    *,
    scale_up_tier_index: int = 0,
) -> int:
    """Cumulative number of devices reachable through tier `scale_up_tier_index` (inclusive).

    `scale_up_tier_index = 0` returns the ports of tier 0 alone — the
    innermost domain (e.g., 72 for NVL72; 16 for the d-Matrix pair-of-cards
    mesh). `scale_up_tier_index = i` returns the cumulative reach
    `prod(tier[k].ports for k in 0..i)` — useful when a deployment treats
    a multi-tier fabric as a single scale-up unit (e.g., d-Matrix tier-1
    PCIe extends the domain to a full server = 16 × 4 = 64 chiplets).

    Out-of-range indices clamp to the last available tier rather than
    raising — so a single-tier system like NVL72 with
    `scale_up_tier_index=1` still returns its tier-0 reach (72) instead of
    erroring.
    """
    chain = system.get_tier_chain(role)
    if not chain:
        raise ValueError(f"No tier chain configured for collective role {role!r}")
    idx = max(0, min(scale_up_tier_index, len(chain) - 1))
    reach = 1
    for t in chain[: idx + 1]:
        reach *= t.ports
    return reach


def enumerate_partitions(
    model: LlmModelSpec,
    system: SystemSpec,
    *,
    num_devices: Optional[int] = None,
    pp_max: int = 32,
    pp_choices: Optional[List[int]] = None,
    sp_choices: Optional[List[int]] = None,
    tp_max_override: Optional[int] = None,
    ep_max_override: Optional[int] = None,
    scale_up_domain_override: Optional[int] = None,
    scale_up_tier_index: int = 0,
    framework=None,
) -> List[PartitionSpec]:
    """Enumerate valid (PP, TP, EP, SP) partitions for `model` on `system`.

    See module docstring for the full list of constraints.

    Parameters
    ----------
    num_devices : int, optional
        Total devices available. Defaults to `system.num_devices`. Override
        when sweeping cluster size at fixed system spec.
    pp_max : int
        Maximum PP. Default 32 (typical production cap — deeper PP starts
        running into per-token-latency / TTFT / microbatch-floor headwinds even with
        inflight batching, but 32 leaves room to explore the cliff).
    pp_choices, sp_choices : list of int, optional
        Override the enumeration ladders. Defaults are the standard ladders
        used across the notebook suite.
    tp_max_override, ep_max_override : int, optional
        Override the auto-derived TP / EP caps. Useful for sensitivity
        sweeps that intentionally cross the natural cap.
    scale_up_domain_override : int, optional
        Override the auto-derived scale-up domain size with an absolute
        value. Takes precedence over `scale_up_tier_index`. Useful when
        the sweep replaces the system fabric to test a hypothetical
        topology.
    framework : FrameworkSpec, optional
        When its `tp_ep_layout` is "co_located", partitions are bounded by
        the co-located replica size (PP x max(TP, EP) x SP). With both TP
        and EP above 1 the shapes kept are TP == EP and, under TP-attention,
        EP a multiple of TP (attention groups of TP devices inside one
        expert group); the rest are left out. Its redundant experts raise
        the EP cap to the number of expert slots. Without it the orthogonal
        bounds apply, as before.
    scale_up_tier_index : int, default 0
        Index into the fabric chain (`system.get_tier_chain(role)`) up to
        which the scale-up domain extends. 0 = innermost tier only
        (default — every collective stays within tier 0 of the fabric);
        1 = cumulative reach through tier 1 (e.g., d-Matrix server-wide
        via PCIe = 16 × 4 = 64); etc. Indices beyond the chain length
        clamp to the last tier. Inert when `scale_up_domain_override` is
        also set.
    """
    if num_devices is None:
        num_devices = system.num_devices
    # A co-located stack overlays TP and EP on the same devices: a replica
    # is PP x max(TP, EP) x SP devices and needs TP == EP when both exceed 1,
    # or under TP-attention EP a multiple of TP (the same rule as
    # `sharding_factors.compose_check`).
    co_located = framework is not None and framework.tp_ep_layout == "co_located"
    grouped_ok = co_located and framework.attention_mode == "tp"

    # TP-attention shards attention by key/value head, so TP <= n_kv; a cache that is not split by head is
    # replicated instead, and TP is then limited by the query heads.
    n_kv = model.n_kv if model.kv_head_split else model.n_q
    n_experts = model.moe.n_experts if model.moe is not None else None

    if tp_max_override is not None:
        tp_max = tp_max_override
    else:
        tp_max = min(n_kv, n_experts) if n_experts is not None else n_kv

    if ep_max_override is not None:
        ep_max = ep_max_override
    else:
        ep_max = n_experts if n_experts is not None else 1
        if n_experts is not None and framework is not None:
            ep_max += max(0, int(getattr(framework, "n_redundant_experts", 0)))

    if scale_up_domain_override is not None:
        scale_up = scale_up_domain_override
    else:
        scale_up = scale_up_domain_size(system, scale_up_tier_index=scale_up_tier_index)

    if pp_choices is None:
        pp_choices = [pp for pp in _DEFAULT_PP_LADDER if pp <= pp_max]
    if sp_choices is None:
        sp_choices = list(_DEFAULT_SP_LADDER)

    tp_choices = _power_of_2_ladder(tp_max)
    ep_choices = _power_of_2_ladder(ep_max)
    if ep_max_override is None and ep_max not in ep_choices and framework is not None and getattr(framework, "n_redundant_experts", 0) > 0:
        ep_choices = ep_choices + [ep_max]     # one expert slot per device (e.g. 256 experts + 64 redundant = EP 320)

    out: List[PartitionSpec] = []
    for pp in pp_choices:
        for tp in tp_choices:
            for ep in ep_choices:
                if co_located and tp > 1 and ep > 1 and tp != ep and not (grouped_ok and ep % tp == 0):
                    continue
                group = max(tp, ep) if co_located else tp * ep
                if group > scale_up:
                    continue
                for sp in sp_choices:
                    if pp * group * sp > num_devices:
                        continue
                    out.append(PartitionSpec(PP=pp, TP=tp, EP=ep, SP=sp))
    return out


def describe_constraints(
    model: LlmModelSpec,
    system: SystemSpec,
    pp_max: int = 32,
    *,
    scale_up_tier_index: int = 0,
) -> str:
    """One-line summary of the active constraints, for notebook printouts."""
    # TP-attention shards attention by key/value head, so TP <= n_kv; a cache that is not split by head is
    # replicated instead, and TP is then limited by the query heads.
    n_kv = model.n_kv if model.kv_head_split else model.n_q
    n_experts = model.moe.n_experts if model.moe is not None else None
    scale_up = scale_up_domain_size(system, scale_up_tier_index=scale_up_tier_index)
    if n_experts is not None:
        tp_max = min(n_kv, n_experts)
        return (
            f"PP ≤ {pp_max}; TP ≤ min(n_kv={n_kv}, n_experts={n_experts}) = {tp_max}; "
            f"EP ≤ n_experts={n_experts}; TP·EP ≤ scale_up={scale_up}"
            f" (tier_idx={scale_up_tier_index})"
        )
    return (
        f"PP ≤ {pp_max}; TP ≤ n_kv={n_kv}; EP = 1 (dense); "
        f"TP·EP ≤ scale_up={scale_up} (tier_idx={scale_up_tier_index})"
    )
