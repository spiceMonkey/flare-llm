"""Topology-aware collective cost dispatcher — collectives/00_summary.md §4–§7.

Walks a fabric chain innermost-first, picking each tier's contribution
based on its `.topology` discriminator. Crossbar tiers flatten to a single
$(\\alpha_\\mathrm{sum}, \\mathrm{BW}_\\min)$ pair consumed by the star
primitives in `collective_cost.py`. Torus tiers route into the dim-decomposed
primitives. Tiers are traversed innermost-first; a collective is said to
"cross" a tier once cumulative reach $\\prod \\mathrm{ports}$ is below the
group size. `G` is never clamped — primitives consume the caller's `G`
regardless of cumulative reach.

**Bit-identity guarantee.** For a tier chain where every crossed tier is a
`CrossbarTier`, this function returns *exactly* the same float as the
pattern `ring_or_tree(M, G, *span_tiers(tiers, G)[:2])`. The crossbar
branch below reproduces that flatten step verbatim — no rounding, no
intermediate arithmetic reshuffling.

A chain that ends in a `CircuitTier` (held optical circuits between blocks)
is composed per phase in `_circuit_cost`. Genuinely mixed crossbar/torus
chains fall back to the crossbar-flatten bound with a `UserWarning`
(explicit hybrid compositions are a follow-up).
"""

from __future__ import annotations

import warnings
import math
from typing import List, Optional, Tuple

from ...specs.system_spec import CircuitTier, TierSpec, span_tiers
from ...utils import GB_TO_BYTES, US_TO_SECONDS
from .partition_layout import Splits
from .collective_cost import (
    circuit_bw,
    direct_exchange_all_gather,
    direct_exchange_all_reduce,
    inc_a2a,
    inc_all_gather,
    inc_all_reduce,
    inc_reduce_scatter,
    p2p_hop,
    pairwise_a2a,
    ring_all_gather,
    ring_all_reduce,
    ring_reduce_scatter,
    torus_a2a,
    torus_all_gather,
    torus_all_reduce,
    tree_all_reduce,
    two_way_ring_all_gather,
    two_way_ring_all_reduce,
)

# Accepted `op` values.
_OPS = ("all_reduce", "all_gather", "moe_a2a", "p2p")

# Accepted `align_policy` values — how a torus chain admits a group of G
# ranks as a sub-torus. See `_align_to_dims` for the semantics.
_ALIGN_POLICIES = ("prefix", "greedy")


def _span_tiers_scaled(
    tiers: List[TierSpec], G: int
) -> Tuple[float, float, int]:
    """Like `span_tiers` but applies per-tier contention coefficients.

    Each tier contributes `alpha_us * tier.eta_alpha` to the α-sum and
    `bw_per_port_GBps * tier.eta_beta` to the BW-min. With the defaults
    `eta_alpha = eta_beta = 1.0` this is bit-identical to `span_tiers`
    (IEEE-754 `x * 1.0 == x` for all finite x). See
    collectives/05_contention_and_congestion.md §4.
    """
    if G <= 1 or not tiers:
        return 0.0, 0.0, 0
    alpha_total = 0.0
    bw_min = float("inf")
    reach = 1
    crossed = 0
    for tier in tiers:
        reach *= max(1, tier.ports)
        alpha_total += tier.alpha_us * tier.eta_alpha
        bw_min = min(bw_min, tier.bw_per_port_GBps * tier.eta_beta)
        crossed += 1
        if reach >= G:
            return alpha_total, bw_min, crossed
    return alpha_total, bw_min, crossed


def cost_collective(
    tiers: List[TierSpec],
    op: str,
    M: float,
    G: int,
    algorithm: str = "ring",
    torus_algorithm: str = "ring",
    inc_enabled: bool = True,
    align_policy: str = "prefix",
    stride: int = 1,
    a2a_fanout: int = 1,
    splits: Optional[Splits] = None,
) -> float:
    """Cost a collective of group size `G` bytes `M` over `tiers`, in seconds.

    `a2a_fanout` (MoE all-to-all on crossbar chains only): peers a rank starts
    per start-up round. 1 is pairwise direct-send, one start-up per peer, and
    reproduces the cost exactly. A larger value prices
    ceil(peers / fanout) start-ups per destination class; 0 means one round.
    The byte term does not change (see `_a2a_fanout_cost`).

    `splits` (MoE all-to-all only, from `partition_layout.place_replicas`): how
    the groups of the system's replicas are split over inner islands. The cost
    is the mean over replicas, each at the slowest of its stages; a group's
    slowest rank sets its time. None (default): spread evenly over the fewest
    islands.

    Args:
      tiers: innermost-first tier list (typically `system.get_tier_chain(coll)`).
      op: one of "all_reduce", "all_gather", "moe_a2a", "p2p".
      M: per-rank message size in bytes.
      G: collective group size (number of ranks).
      algorithm: "ring", "tree" or "tree_pipelined" — software schedule on
        the crossbar path for AR ("ring" only for MoE-A2A). Ignored for
        `all_gather` (always ring) and `p2p` (single hop), and on torus
        tiers (see `torus_algorithm`). "inc" asks for the in-network path
        outright, with the cheapest software schedule on any phase whose
        tier has no in-network support.
      torus_algorithm: "ring" (dim-by-dim) or "swing". "swing" raises
        `NotImplementedError` — reserved for a future Swing-AR primitive.
      inc_enabled: when True, in-network collectives (INC) are a candidate
        on every crossbar tier that declares `inc != "none"` (`"hw_a2a"`
        for MoE-A2A), and the cheaper of the INC path and the software
        `algorithm` is returned — a runtime is never forced onto the
        switch path when its software schedule is faster. On a multi-tier
        chain INC is applied per phase of the hierarchical schedule
        (collectives/03_hierarchical_topologies.md §3.1), so a tier
        without it keeps its software phase. When False, software only.
        Inert on torus and on mixed chains.
      align_policy: "prefix" (default) or "greedy" — which sub-torus layouts
        a torus chain admits for a group of `G` ranks (see `_align_to_dims`).
        Group sizes that fail the policy fall back to a flat-ring bound with
        a `UserWarning`. Inert on crossbar chains.
      stride: device slots each rank of the group occupies under the nested
        layout (see `partition_layout.axis_stride`). The group physically
        spans `G · stride` devices, so that product — not `G` — decides
        which tiers the collective crosses, and an inner island of `ports`
        devices holds only `ports // stride` of the group's ranks. Example:
        expert parallelism over tensor-parallel groups of 8 on 8-GPU boxes
        has stride 8, so every EP peer sits in another box. Default 1
        (ranks are adjacent devices) reproduces the unstrided cost exactly.
        Inert on torus chains, where an outer axis takes its own dimension.

    Returns:
      Collective time in seconds. Returns 0.0 for G <= 1 or empty tier list.
    """
    if op not in _OPS:
        raise ValueError(f"Unknown op: {op!r}; allowed: {_OPS}")
    if align_policy not in _ALIGN_POLICIES:
        raise ValueError(
            f"Unknown align_policy: {align_policy!r}; allowed: {_ALIGN_POLICIES}"
        )
    if G <= 1 or not tiers:
        return 0.0
    if splits is not None and op == "moe_a2a":
        return sum(share * max(
            _cost_collective(tiers, op, M, G, algorithm, torus_algorithm, inc_enabled, align_policy, stride, a2a_fanout, split)
            for split in stages) for share, stages in splits)
    return _cost_collective(tiers, op, M, G, algorithm, torus_algorithm, inc_enabled, align_policy, stride, a2a_fanout, None)


def _cost_collective(
    tiers: List[TierSpec], op: str, M: float, G: int, algorithm: str, torus_algorithm: str, inc_enabled: bool,
    align_policy: str, stride: int, a2a_fanout: int, split: Optional[Tuple[int, ...]],
) -> float:
    """`cost_collective` for one group: `split` is its ranks per inner island."""
    # Walk tiers innermost-first, collecting those the collective crosses.
    # Matches `span_tiers` semantics: stop once cumulative reach covers the
    # devices the group physically spans (G ranks, `stride` slots apart).
    stride = max(1, int(stride))
    span = G * stride
    crossed: List[TierSpec] = []
    reach = 1
    for tier in tiers:
        reach *= max(1, tier.ports)
        crossed.append(tier)
        if reach >= span:
            break

    # Ranks of this group that share one inner island. With stride 1 this is
    # the inner tier's port count (the pre-stride behavior).
    G_pod = max(1, max(1, crossed[0].ports) // stride)

    classes = {_routing_class(t) for t in crossed}

    # Pure crossbar (CrossbarTier or full mesh): delegate to _span_tiers_scaled
    # so the α-sum / BW-min accumulation order is byte-identical to the
    # pre-refactor path. Full mesh routes through the same primitives because
    # cost formulas are identical (single hop, full bisection).
    if classes == {"crossbar"}:
        # Software schedule named by the caller, and the in-network (INC)
        # alternative where the fabric offers one. The cheaper of the two is
        # used: INC is a capability of the fabric, not an obligation.
        t_inc = (
            _crossbar_inc_cost(op, M, G, crossed, G_pod, algorithm, a2a_fanout, split)
            if inc_enabled else None
        )
        if algorithm == "inc" and op != "p2p":
            if t_inc is not None:
                return t_inc
            # "inc" requested on a chain with no in-network support for
            # this op: fall back to the cheapest software schedule.
            if op == "moe_a2a" and a2a_fanout != 1:
                return _a2a_fanout_cost(tiers, M, G, crossed, G_pod, span, a2a_fanout, split)
            return min(
                _crossbar_software_cost(tiers, op, M, G, crossed, G_pod, span, alg, split)
                for alg in _software_algorithms(op)
            )
        if op == "moe_a2a" and a2a_fanout != 1:
            t_sw = _a2a_fanout_cost(tiers, M, G, crossed, G_pod, span, a2a_fanout, split)
        else:
            t_sw = _crossbar_software_cost(tiers, op, M, G, crossed, G_pod, span, algorithm, split)
        return t_sw if t_inc is None else min(t_sw, t_inc)

    # Pure torus (TorusTier or k-D mesh): dispatch to torus primitives.
    # k-D mesh tiers use the same dim-decomposed primitives but pass
    # `wraparound=False` to torus_moe_all_to_all (halved bisection → /4).
    if classes == {"torus"}:
        if torus_algorithm == "swing":
            raise NotImplementedError(
                "torus_algorithm='swing' not yet implemented."
            )
        if torus_algorithm != "ring":
            raise ValueError(
                f"Unsupported torus_algorithm: {torus_algorithm!r}"
            )
        return _torus_cost(op, M, G, crossed, align_policy)

    # Held circuits between blocks: compose per phase, like the hierarchical
    # crossbar path, with the outer phase on the wiring's own schedule.
    if "circuit" in classes:
        return _circuit_cost(op, M, G, crossed, stride, inc_enabled, a2a_fanout, split)

    # Genuinely mixed crossbar/torus (or mesh-mixed): fall back to crossbar-
    # flatten so the interface stays live and numerically bounded; emit a
    # warning so callers notice. Explicit hybrid compositions are a follow-up.
    topologies = {t.topology for t in crossed}
    warnings.warn(
        f"cost_collective: topology mix {sorted(topologies)} not yet "
        f"modeled; falling back to crossbar-flatten bound.",
        UserWarning,
        stacklevel=2,
    )
    alpha_us, bw_GBps, _ = _span_tiers_scaled(tiers, span)
    return _crossbar_cost(
        op, M, G, alpha_us * US_TO_SECONDS, bw_GBps * GB_TO_BYTES, algorithm
    )


def enumerate_options(
    tiers: List[TierSpec],
    op: str,
    M: float,
    G: int,
    inc_enabled: bool = True,
    align_policy: str = "prefix",
    stride: int = 1,
    a2a_fanout: int = 1,
    splits: Optional[Splits] = None,
) -> List[Tuple[str, float]]:
    """Enumerate admissible (algorithm_name, cost_seconds) pairs for a collective.

    The post-partition optimizer (`core/collective_algo_opt.py`) consumes this
    surface to pick the optimal SW algorithm per (phase × collective). For each
    (op, tier-chain, M, G, inc_enabled) tuple, returns every algorithm the
    dispatcher supports for that cell, paired with its α-β cost in seconds.

    Algorithm name space:
      - Star (single-tier or multi-tier crossbar):
          AR:        "ring", "tree", "tree_pipelined", optionally "inc"
          AG:        "ring", optionally "inc"
          MoE A2A:   "ring" (= pairwise direct-send), optionally "inc"
          P2P:       "p2p" (single hop, no algorithm choice)
      - Torus:
          all ops:   "torus-dim-ring"  (single option; INC structurally absent
                                        on torus per `system_spec.TorusTier`)
      - Mixed crossbar/torus: same as the dispatcher's flat-fallback path
                              (warns at cost_collective time, not here).

    "tree" maps to the literal P=1 binomial tree (BW coefficient = log_G);
    "tree_pipelined" maps to the asymptotic P→P* form (BW coefficient = 1)
    that NCCL ships at bulk M.

    INC eligibility (collectives/04_in_network_collectives.md):
      - AR / AG via "inc" needs a crossed tier that declares `inc != "none"`.
        On a multi-tier chain INC is applied per phase of the hierarchical
        schedule (collectives/03_hierarchical_topologies.md §3.1): a tier
        without it keeps its (cheapest) software phase.
      - MoE A2A via "inc" needs `inc == "hw_a2a"` (sharp_class does not
        accelerate A2A).
      - When `inc_enabled=False`, no "inc" entries are returned.
    "inc" is one more candidate: it is not assumed to be the cheapest.

    `align_policy` is forwarded to the torus path so the optimizer prices the
    same sub-torus layouts the dispatcher will later use. Inert on crossbar.
    `stride` has the same meaning as in `cost_collective` (device slots per
    rank of the group); inert on torus. `a2a_fanout` has the same meaning too,
    so the software all-to-all is offered at the price the dispatcher charges;
    so has `splits`.

    Returns:
      Ordered list of (name, cost_seconds) pairs. Empty for G <= 1 or empty
      tier list (no work to enumerate). The optimizer picks `min(.., key=cost)`.
    """
    if op not in _OPS:
        raise ValueError(f"Unknown op: {op!r}; allowed: {_OPS}")
    if align_policy not in _ALIGN_POLICIES:
        raise ValueError(
            f"Unknown align_policy: {align_policy!r}; allowed: {_ALIGN_POLICIES}"
        )
    if G <= 1 or not tiers:
        return []
    if splits is not None and op == "moe_a2a":
        # Which algorithms exist depends on the fabric, not on the split.
        priced = [(share, [_enumerate_options(tiers, op, M, G, inc_enabled, align_policy, stride, a2a_fanout, split)
                           for split in stages]) for share, stages in splits]
        names = [name for name, _ in priced[0][1][0]]
        return [(name, sum(share * max(options[i][1] for options in stages) for share, stages in priced))
                for i, name in enumerate(names)]
    return _enumerate_options(tiers, op, M, G, inc_enabled, align_policy, stride, a2a_fanout, None)


def _enumerate_options(
    tiers: List[TierSpec], op: str, M: float, G: int, inc_enabled: bool, align_policy: str, stride: int,
    a2a_fanout: int, split: Optional[Tuple[int, ...]],
) -> List[Tuple[str, float]]:
    """`enumerate_options` for one group: `split` is its ranks per inner island."""

    # Walk tiers innermost-first, collecting those the collective crosses.
    # Same semantics as cost_collective (strided span, ranks per island).
    stride = max(1, int(stride))
    span = G * stride
    crossed: List[TierSpec] = []
    reach = 1
    for tier in tiers:
        reach *= max(1, tier.ports)
        crossed.append(tier)
        if reach >= span:
            break
    G_pod = max(1, max(1, crossed[0].ports) // stride)

    classes = {_routing_class(t) for t in crossed}

    # Pure torus / k-D mesh: dim-decomposed-ring is the only shipped algorithm;
    # INC is structurally absent (TorusTier and MeshTier have no inc field).
    # p2p is a single hop on torus too.
    if classes == {"torus"}:
        cost = _torus_cost(op, M, G, crossed, align_policy)
        name = "p2p" if op == "p2p" else "torus-dim-ring"
        return [(name, cost)]

    # Circuits between blocks: the wiring fixes the outer schedule, so there is
    # one option; it already uses in-network inner phases where they are cheaper.
    if "circuit" in classes:
        cost = _circuit_cost(op, M, G, crossed, stride, inc_enabled, a2a_fanout, split)
        return [("p2p" if op == "p2p" else "ring", cost)]

    # Pure crossbar (or mixed — falls into crossbar-flatten path with a warn at
    # cost_collective time; here we silently mirror the dispatcher's behavior).
    options: List[Tuple[str, float]] = []
    # Every peer in a different inner island ⇒ the collective runs on the
    # outer tier(s) alone (same rule as cost_collective).
    outer_only = len(crossed) > 1 and classes == {"crossbar"} and G_pod <= 1
    if outer_only:
        alpha_us = sum(t.alpha_us * t.eta_alpha for t in crossed[1:])
        bw_GBps = min(t.bw_per_port_GBps * t.eta_beta for t in crossed[1:])
    else:
        alpha_us, bw_GBps, _ = _span_tiers_scaled(tiers, span)
    alpha_s = alpha_us * US_TO_SECONDS
    bw_Bps = bw_GBps * GB_TO_BYTES

    if op == "p2p":
        options.append(("p2p", _crossbar_cost(op, M, G, alpha_s, bw_Bps, "ring")))
        return options

    # AR / AG: multi-tier crossbar routes through hierarchical
    # (collectives/03_hierarchical_topologies.md §2); single-tier crossbar
    # (and the mixed-chain fallback) use the flat path. The `ring`/`tree`
    # names map to the outer-phase choice on multi-tier; inner is always ring.
    use_hierarchical = (
        len(crossed) > 1
        and classes == {"crossbar"}
        and not outer_only
        and op in ("all_reduce", "all_gather")
    )

    def _flat(t_flat: float, alg: str) -> float:
        # Single-tier crossbar that opts into grouped schedules (same rule
        # as cost_collective); a no-op everywhere else.
        if classes != {"crossbar"}:
            return t_flat
        return _with_schedule_islands(t_flat, op, M, G, crossed, stride, alg)

    if op == "all_gather":
        if use_hierarchical:
            options.append(
                ("ring", _hierarchical_crossbar_cost(op, M, G, crossed, "ring", G_pod))
            )
        else:
            options.append(("ring", _flat(_crossbar_cost(op, M, G, alpha_s, bw_Bps, "ring"), "ring")))
    elif op == "all_reduce":
        if use_hierarchical:
            options.append(
                ("ring", _hierarchical_crossbar_cost(op, M, G, crossed, "ring", G_pod))
            )
            options.append(
                ("tree", _hierarchical_crossbar_cost(op, M, G, crossed, "tree", G_pod))
            )
            options.append(
                ("tree_pipelined", _hierarchical_crossbar_cost(op, M, G, crossed, "tree_pipelined", G_pod))
            )
        else:
            for alg in ("ring", "tree", "tree_pipelined"):
                options.append((alg, _flat(_crossbar_cost(op, M, G, alpha_s, bw_Bps, alg), alg)))
    elif op == "moe_a2a":
        # MoE A2A: multi-tier crossbar uses per-destination-class accounting
        # (collectives/03_hierarchical_topologies.md §2); single-tier uses flat pairwise.
        if a2a_fanout != 1 and classes == {"crossbar"}:
            options.append(("ring", _a2a_fanout_cost(tiers, M, G, crossed, G_pod, span, a2a_fanout, split)))
        elif len(crossed) > 1 and classes == {"crossbar"} and not outer_only:
            options.append(("ring", _hierarchical_a2a_cost(M, G, crossed, G_pod, split=split)))
        else:
            options.append(("ring", _crossbar_cost(op, M, G, alpha_s, bw_Bps, "ring")))

    # INC variant — only on pure crossbar (CrossbarTier; full mesh has no
    # `inc` field so it's automatically excluded by `_is_inc`). Priced as
    # in `cost_collective(algorithm="inc")`: INC on every phase whose tier
    # supports it, the cheapest software schedule on the others.
    if inc_enabled and classes == {"crossbar"}:
        t_inc = _crossbar_inc_cost(op, M, G, crossed, G_pod, "inc", a2a_fanout, split)
        if t_inc is not None:
            options.append(("inc", t_inc))

    return options


# ────────────────────────────────────────────────────────────
# Crossbar path (bit-identical to pre-refactor span_tiers flatten)
# ────────────────────────────────────────────────────────────

def _is_inc(tier: TierSpec) -> bool:
    """Tier supports any INC capability (sharp_class or hw_a2a)."""
    return getattr(tier, "inc", "none") != "none"


def _is_hw_a2a(tier: TierSpec) -> bool:
    """Tier supports HW A2A specifically (Tomahawk Ultra / Rubin)."""
    return getattr(tier, "inc", "none") == "hw_a2a"


def _routing_class(tier: TierSpec) -> str:
    """Return the dispatcher's cost-routing class for a tier.

    "crossbar"    — single-tier-equivalent: CrossbarTier OR full mesh
                     (cost = single hop, full bisection).
    "torus"       — dim-decomposed: TorusTier OR k-D mesh
                     (cost = open-line bucket brigade; A2A bisection-bound).
    "circuit"     — CircuitTier: held circuits between blocks of devices.
    """
    topo = getattr(tier, "topology", "crossbar")
    if topo == "crossbar":
        return "crossbar"
    if topo == "torus":
        return "torus"
    if topo == "mesh":
        # Full mesh routes through crossbar primitives; k-D mesh through torus.
        return "crossbar" if getattr(tier, "full", False) else "torus"
    if topo == "circuit":
        return "circuit"
    raise ValueError(f"unknown tier topology: {topo!r}")


def _all_wraparound(crossed: List[TierSpec]) -> bool:
    """True iff every torus-routed tier has wraparound edges.

    TorusTier always has wraparound. MeshTier with `full=False` is a k-D
    mesh and does NOT have wraparound. Determines the bisection coefficient
    on `torus_moe_all_to_all` (D_max/8 vs D_max/4).
    """
    for t in crossed:
        if getattr(t, "topology", None) == "mesh" and not getattr(t, "full", False):
            return False
    return True


def _software_algorithms(op: str) -> Tuple[str, ...]:
    """Software schedules the crossbar path ships for `op`."""
    if op == "all_reduce":
        return ("ring", "tree", "tree_pipelined")
    return ("ring",)


def _inc_capable(tier: TierSpec, op: str) -> bool:
    """Tier can run `op` in-network (A2A needs the hw_a2a class)."""
    return _is_hw_a2a(tier) if op == "moe_a2a" else _is_inc(tier)


def _crossbar_software_cost(
    tiers: List[TierSpec],
    op: str,
    M: float,
    G: int,
    crossed: List[TierSpec],
    G_pod: int,
    span: int,
    algorithm: str,
    split: Optional[Tuple[int, ...]] = None,
) -> float:
    """Software cost of `op` on a pure-crossbar chain (no INC anywhere)."""
    # Multi-tier crossbar AR / AG: route through the hierarchical RS →
    # sub-AR → AG composition (collectives/03_hierarchical_topologies.md §2). Inner = first
    # crossed tier; outer = remaining crossed tier(s) flattened. Single-
    # tier still uses the flat path. The `algorithm` knob maps to the
    # outer phase's choice (inner is always ring — only shipped).
    if len(crossed) > 1 and G_pod <= 1:
        # Every peer is in a different inner island: the collective runs
        # entirely on the outer tier(s); the inner fabric carries nothing.
        alpha_us = sum(t.alpha_us * t.eta_alpha for t in crossed[1:])
        bw_GBps = min(t.bw_per_port_GBps * t.eta_beta for t in crossed[1:])
        return _crossbar_cost(
            op, M, G, alpha_us * US_TO_SECONDS, bw_GBps * GB_TO_BYTES, algorithm
        )
    if len(crossed) > 1 and op in ("all_reduce", "all_gather"):
        return _hierarchical_crossbar_cost(op, M, G, crossed, algorithm, G_pod)
    # Multi-tier crossbar MoE A2A: per-destination-class accounting
    # (collectives/03_hierarchical_topologies.md §2). A2A doesn't telescope — cost itemizes by
    # destination class (intra-pod / outer). The `algorithm` knob is
    # ignored (only pairwise direct-send is shipped; tree is deprecated).
    if len(crossed) > 1 and op == "moe_a2a":
        return _hierarchical_a2a_cost(M, G, crossed, G_pod, split=split)
    alpha_us, bw_GBps, _ = _span_tiers_scaled(tiers, span)
    t_flat = _crossbar_cost(
        op, M, G, alpha_us * US_TO_SECONDS, bw_GBps * GB_TO_BYTES, algorithm
    )
    return _with_schedule_islands(t_flat, op, M, G, crossed, span // max(1, G), algorithm)


def _with_schedule_islands(
    t_flat: float,
    op: str,
    M: float,
    G: int,
    crossed: List[TierSpec],
    stride: int,
    algorithm: str,
) -> float:
    """Cheaper of the flat schedule and the grouped one on a single tier that
    declares `schedule_island_ports` (see `CrossbarTier`).

    The grouped schedule is the hierarchical composition of
    collectives/03_hierarchical_topologies.md §2 with both phases on the same
    switch: islands of `schedule_island_ports // stride` ranks, exactly the
    split a tiered chain with that inner radix gets. Every term of that
    composition is monotone in α and 1/BW, so a flat fabric that is no slower
    than a tiered chain's tiers never prices above it. Returns `t_flat`
    unchanged when the tier does not opt in, for A2A and p2p (no grouping
    gain: every pair carries its own payload), and for groups that fit in one
    island.
    """
    if len(crossed) != 1 or op not in ("all_reduce", "all_gather"):
        return t_flat
    tier = crossed[0]
    g_island = int(getattr(tier, "schedule_island_ports", 0)) // max(1, stride)
    if g_island < 2 or G <= g_island:
        return t_flat
    return min(
        t_flat,
        _hierarchical_crossbar_cost(op, M, G, [tier, tier], algorithm, g_island),
    )


def _crossbar_inc_cost(
    op: str,
    M: float,
    G: int,
    crossed: List[TierSpec],
    G_pod: int,
    algorithm: str,
    a2a_fanout: int = 1,
    split: Optional[Tuple[int, ...]] = None,
) -> Optional[float]:
    """Cost of `op` with in-network collectives on a pure-crossbar chain.

    Returns None when no phase of the collective can run in-network (no
    capable tier, or `op` is a point-to-point hop).

    Single tier: the INC primitive on that switch.

    Multi-tier (collectives/03_hierarchical_topologies.md §3.1): INC is
    installed per tier and replaces that tier's phase of the hierarchical
    schedule — inner reduce-scatter and all-gather on the inner switch, the
    outer sub-all-reduce (on its telescoped payload) on the outer tiers. A
    tier without INC keeps its software phase: `algorithm` for the outer
    all-reduce, or the cheapest software schedule when `algorithm="inc"`.
    When every crossed tier is capable, one flat transaction through the
    whole aggregation tree is the other candidate and the cheaper of the
    two is returned: the flat form moves the whole payload at the narrowest
    link, which costs several times more than the per-phase form once the
    payload is large and the outer tier much slower than the inner one.

    `a2a_fanout` sets the start-up rounds of an all-to-all's software part.
    """
    if op == "p2p":
        return None
    if len(crossed) == 1:
        if not _inc_capable(crossed[0], op):
            return None
        return _inc_crossbar_cost(op, M, G, crossed)

    inc_inner = _inc_capable(crossed[0], op)
    inc_outer = all(_inc_capable(t, op) for t in crossed[1:])
    if G_pod <= 1:
        # Every peer is in a different inner island: the collective runs on
        # the outer tier(s) alone, so only their INC capability matters.
        if not inc_outer:
            return None
        return _inc_crossbar_cost(op, M, G, crossed[1:])
    if not (inc_inner or inc_outer):
        return None
    candidates: List[float] = []
    if inc_inner and inc_outer:
        # One flat transaction through the k-tier aggregation tree
        # (collectives/04_in_network_collectives.md §2.2): 2·Σα_switch and
        # the whole payload at the narrowest link. Wins at small payloads,
        # where three per-phase round trips cost more than one.
        candidates.append(_inc_crossbar_cost(op, M, G, crossed))
    if op == "moe_a2a":
        candidates.append(_hierarchical_a2a_cost(
            M, G, crossed, G_pod, inc_inner=inc_inner, inc_outer=inc_outer, fanout=a2a_fanout, split=split
        ))
        return min(candidates)
    # Outer phase without INC needs a software schedule.
    if inc_outer or op != "all_reduce":
        outer_algs: Tuple[str, ...] = ("ring",)
    elif algorithm == "inc":
        outer_algs = _software_algorithms(op)
    else:
        outer_algs = (algorithm,)
    candidates.extend(
        _hierarchical_crossbar_cost(
            op, M, G, crossed, alg, G_pod, inc_inner=inc_inner, inc_outer=inc_outer
        )
        for alg in outer_algs
    )
    return min(candidates)


def _crossbar_cost(
    op: str, M: float, G: int, alpha_s: float, bw_Bps: float, algorithm: str
) -> float:
    if op == "p2p":
        return p2p_hop(M, alpha_s, bw_Bps)
    if op == "all_gather":
        return ring_all_gather(M, G, alpha_s, bw_Bps)
    if op == "all_reduce":
        if algorithm == "ring":
            return ring_all_reduce(M, G, alpha_s, bw_Bps)
        if algorithm == "tree":
            return tree_all_reduce(M, G, alpha_s, bw_Bps)
        if algorithm == "tree_pipelined":
            return tree_all_reduce(M, G, alpha_s, bw_Bps, pipelined=True)
        raise ValueError(f"Unsupported algorithm for all_reduce: {algorithm!r}")
    if op == "moe_a2a":
        # Single-direction A2A cost. The MoE Dispatch+Combine round-trip is
        # accounted for by the caller via n_EP=2 collectives per MoE layer
        # (one dispatch + one combine), each costing one t_EP. See
        # decode.md §5.2 + §5.5.
        if algorithm == "ring":
            return pairwise_a2a(M, G, alpha_s, bw_Bps)
        raise ValueError(f"Unsupported algorithm for moe_a2a: {algorithm!r}")
    raise AssertionError(f"unreachable op={op!r}")  # caller validated


# ────────────────────────────────────────────────────────────
# Hierarchical crossbar path — RS → sub-AR → AG composition for AR;
# inner-then-outer cascade for AG / RS. Per collectives/03_hierarchical_topologies.md §2.
# ────────────────────────────────────────────────────────────

def _hierarchical_crossbar_cost(
    op: str,
    M: float,
    G: int,
    crossed: List[TierSpec],
    outer_alg: str,
    G_inner: Optional[int] = None,
    inc_inner: bool = False,
    inc_outer: bool = False,
) -> float:
    """Hierarchical crossbar AR / AG / RS for multi-tier chains.

    Inner = first crossed tier; outer = remaining crossed tiers flattened to
    a single $(\\alpha_\\mathrm{sum}, \\mathrm{BW}_\\min)$ pair (recursive
    decomposition for k > 2 crossed tiers is a follow-up). Inner uses ring
    (the only shipped variant for inner RS / AG); outer uses `outer_alg ∈
    {ring, tree}` for AR.

    AR (collectives/03_hierarchical_topologies.md §2): inner RS + outer sub-AR(M·L/N) + inner AG.
    AG (collectives/03_hierarchical_topologies.md §2): inner AG + outer AG(G_inner·M).
    RS: outer RS(M/L) + inner RS(M/N) — time-reverse of AG.

    All three preserve the flat-ring β coefficient (telescoping); the α-side
    compresses from $2(N-1)\\alpha$ to $2((G_\\mathrm{inner}{-}1)\\alpha_\\mathrm{inner}
    + (L{-}1)\\alpha_\\mathrm{outer})$ for AR.

    `inc_inner` / `inc_outer` run that tier's phases in-network
    (collectives/03_hierarchical_topologies.md §3.1): each INC phase pays
    $2\\,\\alpha_\\mathrm{switch}$ per switch tier instead of its software
    hop count, and the outer sub-AR also gets the all-reduce bandwidth lift.
    The inner RS and AG keep their bandwidth term — they never had the
    dual-touch penalty.
    """
    # Inner / outer split. Inner is the first crossed tier; outer is the rest.
    inner_tier = crossed[0]
    outer_tiers = crossed[1:]
    if not outer_tiers:
        # Single tier — caller should have routed to flat path. Defensive.
        raise AssertionError(
            "_hierarchical_crossbar_cost called with single-tier chain"
        )

    # Ranks per inner island: the inner tier's port count unless the caller
    # passes the strided value (`cost_collective`'s `G_pod`).
    if G_inner is None:
        G_inner = max(1, inner_tier.ports)
    G_inner = max(1, min(G_inner, G))
    # Outer-tier rank count: the islands the group occupies. A group that is
    # not a whole multiple of an island still spills into one more island
    # (80 ranks on 72-port islands is two islands, not one), and its ranks
    # are then spread evenly over those islands.
    L = max(1, math.ceil(G / G_inner))
    G_inner = max(1, math.ceil(G / L))

    alpha_inner_s = (
        inner_tier.alpha_us * inner_tier.eta_alpha * US_TO_SECONDS
    )
    bw_inner_Bps = (
        inner_tier.bw_per_port_GBps * inner_tier.eta_beta * GB_TO_BYTES
    )

    # Outer (alpha, BW): flatten across remaining crossed tiers. For 2-tier
    # chains this is a single tier; for 3+ tiers it's a flat approximation
    # (recursive hierarchical is a follow-up).
    alpha_outer_us = sum(t.alpha_us * t.eta_alpha for t in outer_tiers)
    bw_outer_GBps = min(
        t.bw_per_port_GBps * t.eta_beta for t in outer_tiers
    )
    alpha_outer_s = alpha_outer_us * US_TO_SECONDS
    bw_outer_Bps = bw_outer_GBps * GB_TO_BYTES

    # Per-phase primitives. In-network phases use the switch latency
    # (`inc_alpha_us`, or the tier's `alpha_us` when no override is set).
    if inc_inner:
        alpha_inner_s = _inc_alpha_us([inner_tier]) * US_TO_SECONDS
        inner_rs, inner_ag = inc_reduce_scatter, inc_all_gather
    else:
        inner_rs, inner_ag = ring_reduce_scatter, ring_all_gather
    if inc_outer:
        alpha_outer_s = _inc_alpha_us(outer_tiers) * US_TO_SECONDS
        outer_rs, outer_ag = inc_reduce_scatter, inc_all_gather
    else:
        outer_rs, outer_ag = ring_reduce_scatter, ring_all_gather

    if op == "all_reduce":
        # Inner RS + outer sub-AR + inner AG.
        # M = per-rank full vector (AR convention, unchanged upstream).
        # New AG/RS convention: M = per-rank pre-scatter input / gathered
        # output, so inner RS and inner AG both pass the full M.
        t_inner_rs = inner_rs(
            M, G_inner, alpha_inner_s, bw_inner_Bps
        )
        # Outer sub-AR: payload per rank after inner RS = M / G_inner.
        M_outer = M / G_inner
        if L <= 1:
            t_outer = 0.0
        elif inc_outer:
            t_outer = inc_all_reduce(M_outer, alpha_outer_s, bw_outer_Bps)
        elif outer_alg == "ring":
            t_outer = ring_all_reduce(
                M_outer, L, alpha_outer_s, bw_outer_Bps
            )
        elif outer_alg == "tree":
            t_outer = tree_all_reduce(
                M_outer, L, alpha_outer_s, bw_outer_Bps
            )
        elif outer_alg == "tree_pipelined":
            t_outer = tree_all_reduce(
                M_outer, L, alpha_outer_s, bw_outer_Bps, pipelined=True
            )
        else:
            raise ValueError(
                f"Unsupported outer_alg for hierarchical AR: {outer_alg!r}"
            )
        t_inner_ag = inner_ag(
            M, G_inner, alpha_inner_s, bw_inner_Bps
        )
        return t_inner_rs + t_outer + t_inner_ag

    if op == "all_gather":
        # Outer AG → inner AG (03_hierarchical_topologies.md §2.1, and the
        # mirrored `hierarchical_all_gather_ring_ring`). M = per-rank gathered
        # output. The outer phase runs first, while each rank still holds
        # only its own shard, so the slow tier carries the small payload:
        # R ranks (one per group) gather M·R/N = M / G_inner. The inner phase
        # then gathers the full M on the fast tier.
        t_outer = outer_ag(
            M / G_inner, L, alpha_outer_s, bw_outer_Bps
        )
        t_inner = inner_ag(
            M, G_inner, alpha_inner_s, bw_inner_Bps
        )
        return t_outer + t_inner

    if op == "reduce_scatter":
        # Inner RS → outer RS: the time-reverse of AG. M = per-rank
        # pre-scatter input. The inner phase shrinks each rank's holding
        # from M to M / G_inner on the fast tier before anything crosses the
        # outer tier.
        t_inner = inner_rs(
            M, G_inner, alpha_inner_s, bw_inner_Bps
        )
        t_outer = outer_rs(
            M / G_inner, L, alpha_outer_s, bw_outer_Bps
        )
        return t_inner + t_outer

    raise AssertionError(
        f"_hierarchical_crossbar_cost: unsupported op={op!r}; AR/AG/RS only"
    )


def _even_spread(G: int, islands: int) -> List[int]:
    """Ranks of a group of `G` in each of `islands` islands, spread evenly."""
    return [G // islands + (i < G % islands) for i in range(islands)]


def _near_ranks(G: int, G_inner: int) -> List[int]:
    """The numbers of group members (itself included) a rank can find in its
    own island, for a group of `G` on islands that hold up to `G_inner` of it.

    The placement is the one `_hierarchical_crossbar_cost` prices the
    all-reduce with: evenly over the fewest islands that hold the group. When
    those islands are not full, a rank has fewer than `G_inner` near peers and
    sends more over the outer tier. The two values (they differ by one when G
    does not divide evenly) are both priced and the slower rank sets the time.
    """
    G_inner = max(1, min(G_inner, G))
    return sorted(set(_even_spread(G, math.ceil(G / G_inner))))


def _a2a_fanout_cost(
    tiers: List[TierSpec],
    M: float,
    G: int,
    crossed: List[TierSpec],
    G_pod: int,
    span: int,
    fanout: int,
    split: Optional[Tuple[int, ...]] = None,
) -> float:
    """Direct-send MoE all-to-all with `fanout` peers started per round.

    Same bytes as `pairwise_a2a` / `_hierarchical_a2a_cost` — every peer gets
    its M / G share, at the rate of the tier its path crosses — but the
    start-up latency is paid per round of `fanout` concurrent sends instead
    of per peer: ceil(peers / fanout) rounds per destination class
    (`fanout <= 0`: one round). Reference: DeepEP's low-latency kernels
    (github.com/deepseek-ai/DeepEP, README of 2025-03-04) report a dispatch
    latency of 163 us at 8 ranks and 194 us at 256 ranks for the same
    7.3 MB per rank over 400 Gb/s InfiniBand, i.e. a time set by the bytes
    with almost no per-peer term.
    """
    def rounds(n: int) -> int:
        if n <= 0:
            return 0
        return 1 if fanout <= 0 else -(-n // fanout)

    if len(crossed) == 1:
        alpha_us, bw_GBps, _ = _span_tiers_scaled(tiers, span)
        bw_Bps = bw_GBps * GB_TO_BYTES
        if bw_Bps <= 0:
            return 0.0
        return rounds(G - 1) * alpha_us * US_TO_SECONDS + (G - 1) / G * M / bw_Bps
    inner, outer = crossed[0], crossed[1:]
    near = sorted(set(split)) if split else _near_ranks(G, G_pod)
    alpha_in = inner.alpha_us * inner.eta_alpha * US_TO_SECONDS
    bw_in = inner.bw_per_port_GBps * inner.eta_beta * GB_TO_BYTES
    alpha_out = sum(t.alpha_us * t.eta_alpha for t in outer) * US_TO_SECONDS
    bw_out = min(t.bw_per_port_GBps * t.eta_beta for t in outer) * GB_TO_BYTES
    if bw_in <= 0 or (near[0] < G and bw_out <= 0):
        return 0.0
    chunk = M / G

    def rank_time(n_near: int) -> float:
        n_in, n_out = n_near - 1, G - n_near
        return (rounds(n_in) * alpha_in + n_in * chunk / bw_in
                + rounds(n_out) * alpha_out + (n_out * chunk / bw_out if n_out else 0.0))

    return max(rank_time(n) for n in near)


def _hierarchical_a2a_cost(
    M: float,
    G: int,
    crossed: List[TierSpec],
    G_inner: Optional[int] = None,
    inc_inner: bool = False,
    inc_outer: bool = False,
    fanout: int = 1,
    split: Optional[Tuple[int, ...]] = None,
) -> float:
    """Hierarchical A2A per-destination-class accounting (collectives/03_hierarchical_topologies.md §2).

    A2A doesn't decompose hierarchically — every source-destination pair carries
    a distinct payload, so cross-tier permutation traffic equals the full
    $(G-1)/G \\cdot M$ bytes per rank regardless of schedule. The implemented
    pattern is pairwise direct-send with each destination paying its own path
    cost; the total is a destination-weighted sum:

        t = (G_inner − 1) · (α_inner + (M/G)/BW_inner)
          + (G − G_inner) · (α_outer + (M/G)/BW_outer)

    G_inner is the number of the group's ranks in one pod: the pod's capacity
    when the group fills its pods, fewer when it does not (`_near_ranks`), or
    the given `split`.

    Pod boundary = first crossed tier's reach. Same-leaf and cross-
    leaf cross-pod destinations are collapsed into a single "outer" class —
    explicit pod_size override is a future enhancement when 3-tier hierarchies
    (intra-pod / same-leaf / cross-leaf) need to be modeled. Returns the cost
    of one single-direction A2A; the MoE Dispatch+Combine round-trip is
    accounted for by the caller as n_EP=2 collectives per MoE layer (matches
    `pairwise_a2a` and `inc_a2a` conventions).

    `inc_inner` / `inc_outer` (a what-if: no shipping switch documents a
    hardware all-to-all) collapse that destination class's scheduling rounds
    into one switch transaction, $2\\,\\alpha_\\mathrm{switch}$, and leave
    its bytes at the same per-port bound — the `inc_a2a` rule applied per
    class. The other class pays its start-ups per round of `fanout` peers, as
    in `_a2a_fanout_cost`.
    """
    inner_tier = crossed[0]
    outer_tiers = crossed[1:]
    if not outer_tiers:
        raise AssertionError(
            "_hierarchical_a2a_cost called with single-tier chain"
        )

    # Ranks per inner island: the inner tier's port count unless the caller
    # passes the strided value (`cost_collective`'s `G_pod`).
    if G_inner is None:
        G_inner = max(1, inner_tier.ports)
    near = sorted(set(split)) if split else _near_ranks(G, G_inner)

    alpha_inner_s = (
        inner_tier.alpha_us * inner_tier.eta_alpha * US_TO_SECONDS
    )
    bw_inner_Bps = (
        inner_tier.bw_per_port_GBps * inner_tier.eta_beta * GB_TO_BYTES
    )
    alpha_outer_us = sum(t.alpha_us * t.eta_alpha for t in outer_tiers)
    bw_outer_GBps = min(
        t.bw_per_port_GBps * t.eta_beta for t in outer_tiers
    )
    alpha_outer_s = alpha_outer_us * US_TO_SECONDS
    bw_outer_Bps = bw_outer_GBps * GB_TO_BYTES

    chunk = M / G if G > 0 else 0.0  # one-way per-destination payload

    def software(n: int, alpha_s: float, bw_Bps: float) -> float:
        if fanout == 1 or n <= 0:
            return n * (alpha_s + chunk / bw_Bps)
        rounds = 1 if fanout <= 0 else -(-n // fanout)
        return rounds * alpha_s + n * chunk / bw_Bps

    if bw_inner_Bps <= 0 or (near[0] < G and bw_outer_Bps <= 0):
        return 0.0

    def rank_time(n_near: int) -> float:
        n_intra = n_near - 1         # destinations inside the pod
        n_outer = G - n_near         # destinations outside the pod
        if inc_inner and n_intra > 0:
            t_intra = (
                2 * _inc_alpha_us([inner_tier]) * US_TO_SECONDS
                + n_intra * chunk / bw_inner_Bps
            )
        else:
            t_intra = software(n_intra, alpha_inner_s, bw_inner_Bps)
        if n_outer <= 0:
            t_outer = 0.0
        elif inc_outer:
            t_outer = (
                2 * _inc_alpha_us(outer_tiers) * US_TO_SECONDS
                + n_outer * chunk / bw_outer_Bps
            )
        else:
            t_outer = software(n_outer, alpha_outer_s, bw_outer_Bps)
        return t_intra + t_outer

    # Single-direction A2A; caller scales by n_EP=2.
    return max(rank_time(n) for n in near)


# ────────────────────────────────────────────────────────────
# INC path — crossbar tiers with switch-hosted reduction
# ────────────────────────────────────────────────────────────

def _inc_alpha_us(tiers: List[TierSpec]) -> float:
    """Summed one-direction switch latency (μs) of an INC transaction over
    `tiers`: `inc_alpha_us` (or `alpha_us` when the override is 0) per tier,
    scaled by each tier's `eta_alpha`."""
    total = 0.0
    for t in tiers:
        per_tier_alpha_us = t.inc_alpha_us if t.inc_alpha_us > 0.0 else t.alpha_us
        total += per_tier_alpha_us * t.eta_alpha
    return total


def _inc_crossbar_cost(
    op: str, M: float, G: int, crossed: List[TierSpec]
) -> float:
    """Route AR/AG/A2A on an INC-enabled crossbar chain through the INC primitives
    as ONE flat transaction over `crossed` (a single switch, or the outer
    tiers of a group whose every rank sits in a different inner island).
    Groups that fill inner islands and spill across them are composed per
    phase in `_crossbar_inc_cost` instead.

    α aggregation: sum `inc_alpha_us` (or `alpha_us` when the override is 0)
    across every crossed tier, scaled by each tier's `eta_alpha`. This maps
    to the k-tier scale-out depth: one α contribution per tier level. For
    `moe_a2a` this returns one single-direction cost; the caller scales by
    n_EP=2 (Dispatch + Combine).

    BW: narrowest link among crossed tiers, scaled by each tier's `eta_beta`.
    Matches the crossbar α/BW reduction and lets contention modeling
    (collectives/05_contention_and_congestion.md) flow through identically.

    Routing per op (collectives/04_in_network_collectives.md):
      - AR: switch ALU + multicast crossbar; both n_α collapse AND BW-eff
        doubling. Routes through `inc_all_reduce`.
      - AG / RS: multicast or ALU+scatter; α-only collapse, BW unchanged
        (software ring already hits BW_eff = BW). Routes through
        `inc_all_gather` / `inc_reduce_scatter`.
      - A2A: HW crossbar scatter-gather; α-only collapse, BW stays at the
        bisection bound. Routes through `inc_a2a`. Caller (eligibility
        check in cost_collective) is responsible for verifying every tier
        is `hw_a2a` — this branch only fires when the gating allows it.
    """
    alpha_us_total = 0.0
    bw_GBps_min = float("inf")
    for t in crossed:
        per_tier_alpha_us = t.inc_alpha_us if t.inc_alpha_us > 0.0 else t.alpha_us
        alpha_us_total += per_tier_alpha_us * t.eta_alpha
        bw_GBps_min = min(bw_GBps_min, t.bw_per_port_GBps * t.eta_beta)

    alpha_s = alpha_us_total * US_TO_SECONDS
    bw_Bps = bw_GBps_min * GB_TO_BYTES

    if op == "all_reduce":
        return inc_all_reduce(M, alpha_s, bw_Bps)
    if op == "all_gather":
        return inc_all_gather(M, G, alpha_s, bw_Bps)
    if op == "moe_a2a":
        # Single-direction A2A cost; caller multiplies by n_EP=2 (dispatch
        # + combine) at the per-layer accumulator level.
        return inc_a2a(M, G, alpha_s, bw_Bps)
    raise AssertionError(f"INC path reached with unsupported op={op!r}")


# ────────────────────────────────────────────────────────────
# Circuit path — held optical circuits between blocks
# (collectives/06_optical_circuit_switching.md §2.5)
# ────────────────────────────────────────────────────────────

def _circuit_link_Bps(tier: CircuitTier) -> float:
    """Rate of all the circuits between two wired blocks, one direction."""
    others = max(1, tier.ports - 1)
    wired = others if tier.wiring == "mesh" else min(2, others)
    if wired > tier.uplinks_per_block:
        raise ValueError(
            f"circuit tier {tier.name!r}: a {tier.wiring} of {tier.ports} blocks needs {wired} "
            f"uplinks per block, got {tier.uplinks_per_block}"
        )
    uplink_GBps = tier.bw_per_port_GBps if tier.uplink_GBps is None else tier.uplink_GBps
    return circuit_bw(tier.uplinks_per_block, uplink_GBps * tier.eta_beta * GB_TO_BYTES, wired)


def _hop_levels(chain: List[TierSpec], idx: int) -> List[TierSpec]:
    """Levels a hop priced at tier `idx` passes: every level above the
    innermost one up to `idx`, the levels a collective whose ranks all sit in
    different inner islands crosses. A hop inside one island uses its tier."""
    return chain[1:idx + 1] if idx > 0 else chain[:1]


def hop_alpha_us(chain: List[TierSpec], idx: int) -> float:
    """Start-up latency of a point-to-point hop over tier `idx` of `chain`:
    the latencies of the levels it passes add, as in the collectives."""
    return sum(t.alpha_us * t.eta_alpha for t in _hop_levels(chain, idx))


def hop_rate_GBps(chain: List[TierSpec], idx: int, stride: int = 1) -> float:
    """Per-device rate of a point-to-point hop to the device `stride` slots
    away over tier `idx` of `chain` (a pipeline-stage handoff).

    On every packet or torus tier this is the tier's `bw_per_port_GBps` times
    its contention coefficient `eta_beta` (at most 1/s on a tier with
    oversubscription s), as for the collectives that cross it, and with more
    than one level above the innermost the slowest level passed sets it. On a
    circuit tier the devices that cross the same pair of blocks share its
    circuits: `stride` of them when a stage is smaller than a block. A stage
    larger than a block sends to two neighbouring distances, and on a ring
    each hop loads every link it passes, the shorter way round.
    """
    tier = chain[idx]
    if _routing_class(tier) != "circuit":
        return min(t.bw_per_port_GBps * t.eta_beta for t in _hop_levels(chain, idx))
    block = math.prod(max(1, t.ports) for t in chain[:idx])
    W = tier.ports
    q, r = divmod(max(1, stride), block)
    flows = [(n, d) for n, d in ((block - r, q), (r, q + 1)) if n and d]   # (devices per block, blocks away)
    if tier.wiring == "mesh" or W <= 3:
        load = max(n for n, _ in flows)
    else:
        forward = backward = 0.0
        for n, d in flows:
            d = min(d, W - 1)
            if 2 * d == W:
                forward += n * d / 2
                backward += n * d / 2
            elif 2 * d < W:
                forward += n * d
            else:
                backward += n * (W - d)
        load = max(forward, backward)
    return min(_circuit_link_Bps(tier) / load / GB_TO_BYTES, tier.bw_per_port_GBps * tier.eta_beta)


def _ring_peak_load(ranks: List[float], closed: bool) -> float:
    """Chunks on the busiest directed link when blocks holding `ranks` ranks
    exchange one chunk per pair of ranks: the shorter way round a closed ring
    (both ways, half each, at equal length), or along an open line. The two
    directions carry the same load, so one is counted. With every block full
    this is the middle cut: R/4 of the payload on a line, R/8 on a ring.
    """
    R = len(ranks)
    load = [0.0] * R                                  # link i joins blocks i and i + 1
    for a in range(R):
        for hops in range(1, R // 2 + 1 if closed else R - a):
            pair = ranks[a] * ranks[(a + hops) % R]
            if closed and 2 * hops == R:
                pair /= 2
            for i in range(a, a + hops):
                load[i % R] += pair
    return max(load)


def _circuit_cost(
    op: str,
    M: float,
    G: int,
    crossed: List[TierSpec],
    stride: int,
    inc_enabled: bool,
    a2a_fanout: int,
    split: Optional[Tuple[int, ...]] = None,
) -> float:
    """Cost of `op` on a chain whose outermost crossed tier is a `CircuitTier`.

    The composition is the one of a packet spine (`_hierarchical_crossbar_cost`,
    `_hierarchical_a2a_cost`): inner reduce-scatter, outer all-reduce on the
    reduced payload, inner all-gather; for the all-to-all, each destination
    class pays its own path. Only the outer phase differs
    (collectives/06_optical_circuit_switching.md §2.2, §2.3, §2.5):

      mesh  direct exchange between the R blocks of the group, each pair at
            1 / (R - 1) of the device's outer rate;
      ring  both ways round when the group covers the whole ring; one way
            along the open line when it covers part of it; all-to-all bytes
            are relayed by the blocks in between. A group whose ranks sit
            several blocks apart (`stride` above the block size) shares every
            link with the groups interleaved with it.

    All devices of a block are taken as sending at once, as they do when
    every group in the block runs the same collective. The all-to-all
    start-ups are counted exactly as on a packet spine (one per peer, or per
    round of `a2a_fanout` peers), so the two fabrics differ only in bandwidth
    and in the α of the path; a ring adds one α per block a chunk is relayed
    through. As on the packet spine, a group is spread evenly over the
    fewest blocks that hold it (or as `split` says, over neighbouring blocks),
    and its slowest rank and busiest circuits set the time. Inner phases run in-network where the inner tier can and that
    is cheaper.
    """
    tier, inner = crossed[-1], crossed[:-1]
    if len(inner) > 1 or any(_routing_class(t) != "crossbar" for t in inner):
        raise NotImplementedError(
            "a circuit tier is modelled as the outermost tier over at most one crossbar tier; got "
            f"{[t.topology for t in crossed]}"
        )
    block = max(1, inner[0].ports) if inner else 1
    alpha_out = tier.alpha_us * tier.eta_alpha * US_TO_SECONDS
    if op == "p2p":
        return p2p_hop(M, alpha_out, hop_rate_GBps(crossed, len(crossed) - 1, stride) * GB_TO_BYTES)

    g = max(1, min(G, block // stride))               # ranks of the group in one block
    spacing = max(1, stride / block)                  # blocks from one member block to the next
    fits = max(1, block // stride)                    # ranks a block has room for
    R = len(split) if split else min(tier.ports, math.ceil(G / fits))   # blocks the group occupies
    closed = tier.ports > 2 and R * spacing >= tier.ports                # a ring the group goes all the way round
    nic = tier.bw_per_port_GBps * tier.eta_beta * GB_TO_BYTES
    link = _circuit_link_Bps(tier) / block            # one device's share of a block pair's circuits
    if tier.wiring == "ring":
        link /= spacing
        alpha_step = alpha_out * spacing

    if op == "moe_a2a":
        def rounds(n: int) -> int:
            if n <= 0:
                return 0
            return 1 if a2a_fanout <= 0 else -(-n // a2a_fanout)

        chunk = M / G
        ranks = list(split) if split else _even_spread(G, R)   # of this group, per block
        if not split and G > R * fits:                              # groups straddle blocks: their loads average out
            ranks = [G / R] * R
        if tier.wiring == "mesh":
            top = sorted(ranks)[-2:]
            t_relay, peak = 0.0, top[0] * top[1]
        else:
            t_relay = max(0, (R // 2 if closed else R - 1) * spacing - 1) * alpha_out
            peak = _ring_peak_load(ranks, closed)
        # The groups interleaved with this one share the circuits; a device's
        # own NIC only carries what it sends.
        t_circuits = peak * min(stride, block) * chunk / (link * block)

        def rank_time(n_near: int) -> float:
            t_in = 0.0
            if n_near > 1 and inner:
                bw_in = inner[0].bw_per_port_GBps * inner[0].eta_beta * GB_TO_BYTES
                starts = rounds(n_near - 1) * inner[0].alpha_us * inner[0].eta_alpha
                if inc_enabled and _is_hw_a2a(inner[0]):
                    starts = min(starts, 2 * _inc_alpha_us([inner[0]]))
                t_in = starts * US_TO_SECONDS + (n_near - 1) * chunk / bw_in
            return t_in + rounds(G - n_near) * alpha_out + max(t_circuits, (G - n_near) * chunk / nic)

        return t_relay + max(rank_time(n) for n in sorted(set(split or _even_spread(G, R))))

    # All-reduce and all-gather. The group's ranks are spread evenly over its
    # blocks, as on a packet spine.
    g = max(1, math.ceil(G / R))
    M_out = M / g
    if tier.wiring == "mesh":
        outer = direct_exchange_all_reduce if op == "all_reduce" else direct_exchange_all_gather
        t_out = outer(M_out, R, alpha_out, min(nic, (R - 1) * link) / (R - 1))
    elif closed:
        outer = two_way_ring_all_reduce if op == "all_reduce" else two_way_ring_all_gather
        t_out = outer(M_out, R, alpha_step, min(nic, 2 * link))
    else:
        outer = ring_all_reduce if op == "all_reduce" else ring_all_gather
        t_out = outer(M_out, R, alpha_step, min(nic, link))
    if g <= 1:
        return t_out

    sw = inner[0]
    bw_in = sw.bw_per_port_GBps * sw.eta_beta * GB_TO_BYTES
    alpha_in = sw.alpha_us * sw.eta_alpha * US_TO_SECONDS
    t_ag = ring_all_gather(M, g, alpha_in, bw_in)
    t_rs = ring_reduce_scatter(M, g, alpha_in, bw_in)
    if inc_enabled and _is_inc(sw):
        alpha_sw = _inc_alpha_us([sw]) * US_TO_SECONDS
        t_ag = min(t_ag, inc_all_gather(M, g, alpha_sw, bw_in))
        t_rs = min(t_rs, inc_reduce_scatter(M, g, alpha_sw, bw_in))
    if op == "all_gather":
        return t_out + t_ag
    if op == "all_reduce":
        return t_rs + t_out + t_ag
    raise AssertionError(f"unreachable op={op!r}")  # caller validated


# ────────────────────────────────────────────────────────────
# Torus path (Phase B primitives)
# ────────────────────────────────────────────────────────────

def _torus_cost(
    op: str,
    M: float,
    G: int,
    crossed: List[TierSpec],
    align_policy: str = "prefix",
) -> float:
    """Cost a collective on a torus-routed tier chain.

    Accepts both `TorusTier` and k-D-mesh `MeshTier` (full=False); they share
    the same dim-decomposed primitives. Multi-tier chains concatenate their
    `dims` tuples into the effective k-D structure. Dim-alignment is checked
    against the concatenated dims under `align_policy` (see `_align_to_dims`);
    misalignment falls back to a flat-ring conservative bound with a
    `UserWarning`. If any tier is a k-D mesh (no wraparound), `torus_a2a` is
    called with `wraparound=False` (halved bisection → $D_\\mathrm{max}/4$
    on A2A).
    """
    full_dims: Tuple[int, ...] = tuple(
        d for t in crossed for d in t.dims  # type: ignore[attr-defined]
    )
    wraparound = _all_wraparound(crossed)
    # α / BW aggregation for multi-tier torus: sum α (every tier-boundary
    # adds a hop), take min BW (narrowest tier binds). Delegate to the
    # scaled helper for identical accumulation order to the crossbar path
    # and to pick up any per-tier contention coefficients (η=1 default
    # preserves bit-identity with the pre-contention path).
    alpha_us, bw_GBps, _ = _span_tiers_scaled(crossed, G)
    alpha_s = alpha_us * US_TO_SECONDS
    bw_Bps = bw_GBps * GB_TO_BYTES

    subdims, aligned = _align_to_dims(G, full_dims, align_policy)
    if not aligned:
        warnings.warn(
            f"Torus collective G={G} misaligned with dims={full_dims} under "
            f"align_policy={align_policy!r}; using conservative flat-ring bound. "
            f"See collectives/02_topology_mapping.md §3 for dim-aligned layouts.",
            UserWarning,
            stacklevel=3,
        )
        # Conservative bound: flat-ring on G ranks, ignoring dim structure.
        return _crossbar_cost(op, M, G, alpha_s, bw_Bps, algorithm="ring")

    if op == "p2p":
        # Torus p2p is a single-hop forward (PP stage handoff). Use α+M/BW.
        return p2p_hop(M, alpha_s, bw_Bps)
    if op == "all_reduce":
        return torus_all_reduce(M, subdims, alpha_s, bw_Bps)
    if op == "all_gather":
        return torus_all_gather(M, subdims, alpha_s, bw_Bps)
    if op == "moe_a2a":
        # Single-direction A2A cost; caller multiplies by n_EP=2 (dispatch
        # + combine) at the per-layer accumulator level.
        return torus_a2a(M, subdims, alpha_s, bw_Bps,
                         wraparound=wraparound)
    raise AssertionError(f"unreachable op={op!r}")  # caller validated


def _align_to_dims(
    G: int,
    dims: Tuple[int, ...],
    policy: str = "prefix",
) -> Tuple[Tuple[int, ...], bool]:
    """Return (subdims, aligned) — the sub-torus carrying `G` ranks, if any.

    Aligned means the G ranks can be laid out as a sub-torus of `dims`, which
    lets the dim-by-dim ring walk `len(subdims)` ring dims at
    2·Σ(D_i − 1)·α instead of the flat-ring 2·(G − 1)·α. When no sub-torus
    fits, returns the full dims with aligned=False so the caller can fall
    back to the conservative flat-ring bound.

    Two policies differ in which layouts they admit:

      "prefix" (default) — `G == prod(dims[:k])` for some k ≥ 1. Only whole
        leading axes count, so on a (16,16,16) pod exactly G ∈ {16, 256,
        4096} align. Conservative: every admitted layout is a contiguous
        sub-torus of full axes, needing no partitioning of an axis.

      "greedy" — factor G into a subsequence of the axis extents, splitting
        the final axis when it divides evenly (G=64 on (16,16,16) → (16,4);
        G=32 → (16,2)). Admits any G dividing prod(dims), modeling a job
        placed on a sub-box of the torus rather than on whole axes.

    Both policies agree wherever "prefix" aligns — "greedy" strictly widens
    the admitted set, so switching to it can only lower predicted cost.
    """
    if policy == "prefix":
        prefix = 1
        acc: List[int] = []
        for d in dims:
            acc.append(d)
            prefix *= d
            if prefix == G:
                return tuple(acc), True
            if prefix > G:
                return dims, False
        # G exceeds prod(dims) — use full dims and flag as misaligned.
        return dims, prefix == G

    if policy == "greedy":
        sub: List[int] = []
        remaining = G
        for d in dims:
            if remaining == 1:
                break
            if remaining % d == 0:
                # Whole axis consumed; keep factoring into the next one.
                sub.append(d)
                remaining //= d
            elif d % remaining == 0:
                # Final axis splits evenly — take a sub-ring of `remaining`.
                sub.append(remaining)
                remaining = 1
                break
            else:
                # G shares no clean factorization with this axis.
                return dims, False
        return (tuple(sub), True) if remaining == 1 else (dims, False)

    raise ValueError(
        f"Unsupported align_policy: {policy!r}; allowed: "
        f"{sorted(_ALIGN_POLICIES)}"
    )
