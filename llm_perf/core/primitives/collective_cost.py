# ─────────────────────────────────────────────────────────────────────
# AUTO-SYNCED FROM UPSTREAM — DO NOT EDIT LOCALLY
# Source of truth: https://github.com/spiceMonkey/collective-comm
# Path:            code/core/collective_cost.py
# Sync workflow:   .github/workflows/sync-collectives.yml
#
# Edits made directly to this file will be overwritten on the next sync.
# To change behaviour, open a PR against the upstream repo, then re-run
# the sync (or wait for the Monday cron). Local-only adapters belong in
# sibling modules (see e.g. stage_aggregator.py).
#
# Doc-path note: docstrings here reference upstream
# `documentation/modeling/`; that subtree lands locally at
# `documentation/modeling/collectives/`.
# ─────────────────────────────────────────────────────────────────────

"""Collective algorithm cost primitives — α-β cost model.

Source of truth for every formula here is the modeling series under
``documentation/modeling/``:

- ``01_collective_algorithms.md`` — α-β model and per-primitive derivations.
- ``02_topology_mapping.md`` — single-tier specializations (star, torus, mesh).
- ``03_hierarchical_topologies.md`` — multi-tier Clos / fat-tree composition.
- ``04_in_network_collectives.md`` — switch-ALU / multicast / scatter-gather INC.
- ``05_contention_and_congestion.md`` — η contention coefficients.
- ``06_optical_circuit_switching.md`` — circuits as links, direct exchange, rewiring.

Conventions
-----------
``M`` is always the per-rank payload measured in bytes. The exact meaning per
primitive matches the doc convention:

- BC / Reduce: full broadcast / reduce payload.
- AR: full vector each rank starts and ends with.
- AG: total gathered output per rank (``N · shard``).
- RS: total pre-scatter input per rank (``N · shard``).
- A2A: total per-rank A2A payload (``N`` chunks of size ``M/N`` each).
- P2P: single-message payload.

``G`` is the group rank count, ``alpha_s`` is per-hop latency in seconds, and
``bw_Bps`` is the per-rank port bandwidth (one direction) in bytes per second —
on a star each rank has one such port; on a torus / mesh it is the per-link
bandwidth. Each function returns seconds. Functions that take a group return
``0.0`` on no-op group sizes (``G ≤ 1``) so callers can skip shape-level
guards; ``p2p_hop``, ``inc_broadcast``, ``inc_reduce`` and ``inc_all_reduce``
take no group and always price one exchange. A function that prices at least
one exchange raises ``ValueError`` on a non-positive bandwidth (a dead link is
not a free one) and on a negative payload or latency; a group size or torus
dimension that is not a whole number is always a ``ValueError``. (A no-op
group returns ``0.0`` before its payload, latency and bandwidth are examined.)

The circuit functions (``06_optical_circuit_switching.md``) take a different
bandwidth each, named in every docstring, and passing the wrong one is silent:

- ``two_way_ring_*``: the rank's whole budget ``B`` (both neighbours' circuits).
- ``two_way_torus_*``: one dimension's budget (the circuits to both neighbours
  in one dimension).
- ``direct_exchange_*``: one pair, ``BW_pair`` (the circuits to one peer).
- ``rewired_cost``, ``rotating_exchange``: one circuit, ``b``; the port count
  is a separate argument.
- ``ring_*`` / ``torus_*`` on a circuit wiring: one neighbour's circuits.

``circuit_bw`` builds all of these from a port count except the bare ``b``.
Not every circuit function returns seconds: ``circuit_bw`` returns bytes per
second, ``attach_win_range_bytes`` and ``attach_break_even_bytes`` bytes, and
``reconfigurations_needed`` and ``exchange_rounds`` a count (``0`` for a
no-op group).

Pipelined variants
------------------
For schedules that benefit from chunking (BC, Reduce, DBT AR), the
``pipelined`` flag selects between:

- ``pipelined=False`` (default): the literal P=1 schedule with full ``M`` on
  every active link per step. Matches the closed-form derivations in
  ``01_collective_algorithms.md`` §3-§5.
- ``pipelined=True``: the asymptotic P→P* limit where the ``⌈log₂ G⌉`` (or
  ``G-1``) BW multiplier collapses (Appendix C). Hides the ``O(√M)``
  correction. The floor is ``M/BW`` for BC / Reduce and ``2·M/BW`` for DBT AR
  on a single-port fabric (see ``tree_all_reduce``).

Ring AR / AG / RS are *intrinsically* pipelined — their closed forms
already are the asymptote, so no flag is exposed.
"""

import inspect
import math
from typing import Optional, Sequence


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _prod(xs: Sequence[int]) -> int:
    n = 1
    for x in xs:
        n *= x
    return n


def _whole(x) -> bool:
    """True for a finite whole number (an int, or a float such as 8.0)."""
    try:
        return x == int(x)
    except (OverflowError, ValueError):     # inf, nan
        return False


def _all(cond) -> bool:
    """Truth of a comparison whose operands may be scalars or arrays (every element must hold)."""
    return bool(cond.all()) if hasattr(cond, "all") else bool(cond)


def _noop(G: int) -> bool:
    """True for a group that has nothing to exchange (``G ≤ 1``); rejects a
    negative or non-integer rank count."""
    if not _whole(G) or G < 0:
        raise ValueError(f"group size must be a non-negative integer, got {G!r}")
    return G <= 1


def _dims(dims: Sequence[int]) -> tuple[int, ...]:
    """Torus / mesh shape as a tuple of positive integers (any iterable is accepted)."""
    dims = tuple(dims)
    if any(not _whole(d) or d < 1 for d in dims):
        raise ValueError(f"every dimension must be a positive integer, got {dims!r}")
    return dims


def _inner_size(N: int, R: int) -> int:
    """Ranks per outer group; ``R`` must be an integer with ``1 ≤ R ≤ N`` that divides ``N``."""
    if not _whole(N) or not _whole(R) or R < 1 or R > N or N % R != 0:
        raise ValueError(f"R={R} must be an integer in [1, N] that divides N={N}")
    return int(N) // int(R)


def _check_inputs(M: float, alpha_s: float, bw_Bps: float) -> None:
    """Reject a negative payload or latency and a bandwidth that is not positive
    (NaN included). ``M`` and ``alpha_s`` may be arrays; every element is checked."""
    if not _all(M >= 0):
        raise ValueError(f"payload must be non-negative, got {M!r}")
    if not _all(alpha_s >= 0):
        raise ValueError(f"per-hop latency must be non-negative, got {alpha_s!r}")
    if not _all(bw_Bps > 0):
        raise ValueError(f"bandwidth must be positive, got {bw_Bps!r}")


def apply_eta(
    alpha_s: float,
    bw_Bps: float,
    eta_alpha: float = 1.0,
    eta_beta: float = 1.0,
) -> tuple[float, float]:
    """Pre-discount (α, BW) by contention coefficients — ``05_contention_and_congestion.md`` §4.

        α_eff  = α · η_α       (η_α ≥ 1 inflates latency)
        BW_eff = BW · η_β      (η_β ∈ (0, 1] deflates bandwidth)

    The realistic primitive cost is then evaluated by passing
    ``(alpha_eff, bw_eff)`` into any of the cost functions below — no
    algorithm-level plumbing needed (per the per-tier η framing in §4.2).

    Calibration profile (``05_contention_and_congestion.md`` §4.1):

    - Crossbar (NVLink + NVSwitch, no SHARP):    η_α = 1.00, η_β = 0.80
    - NVLS (NVLink SHARP, in-network reduction): η_α = 1.00, η_β = 0.52
    - Torus (assumed placeholder — concurrent groups sharing links, mild
      layout penalty; not a measurement):       η_α = 1.20, η_β = 0.60
    - Fat-tree / Clos at oversubscription s:     η_β ≤ min(η_β_hw, 1/s)   (§4.2)

    Both coefficients must be positive; the ranges above are what the
    coefficients mean, and a value outside them is not rejected.
    """
    if not _all(eta_alpha > 0) or not _all(eta_beta > 0):
        raise ValueError(f"contention coefficients must be positive, got {eta_alpha!r}, {eta_beta!r}")
    return alpha_s * eta_alpha, bw_Bps * eta_beta


# ---------------------------------------------------------------------------
# Point-to-point
# ---------------------------------------------------------------------------


def p2p_hop(M: float, alpha_s: float, bw_Bps: float) -> float:
    """Single send / recv — ``01_collective_algorithms.md`` §8.

        t = α + M / BW

    The building block of every schedule in this module (and the N=2 case of
    broadcast and reduce). Used per inter-stage hop in pipeline parallelism.
    """
    _check_inputs(M, alpha_s, bw_Bps)
    return alpha_s + M / bw_Bps


# ---------------------------------------------------------------------------
# Broadcast (BC)
# ---------------------------------------------------------------------------


def ring_broadcast(
    M: float, G: int, alpha_s: float, bw_Bps: float, pipelined: bool = False
) -> float:
    """Ring (chain) broadcast — ``01_collective_algorithms.md`` §3.1.

        non-pipelined (P=1):       t = (G-1)·α + (G-1) · M / BW
        pipelined (P→P*):          t ≈ (G-1)·α + M / BW

    The pipelined form hides an ``O(√M)`` correction
    ``2·sqrt((G-2)·α·M/BW)`` (Appendix C); it vanishes relative to ``M/BW``
    as ``M → ∞``.
    """
    if _noop(G):
        return 0.0
    _check_inputs(M, alpha_s, bw_Bps)
    bw_coeff = 1.0 if pipelined else (G - 1)
    return (G - 1) * alpha_s + bw_coeff * (M / bw_Bps)


def tree_broadcast(
    M: float, G: int, alpha_s: float, bw_Bps: float, pipelined: bool = False
) -> float:
    """Binomial tree broadcast — ``01_collective_algorithms.md`` §3.2.

        non-pipelined (P=1):    t = ⌈log₂ G⌉·α + ⌈log₂ G⌉ · M / BW
        pipelined (P→P*):       t ≈ ⌈log₂ G⌉·α + M / BW

    Binomial-tree BC is the MPI-library default (MPICH / Open MPI). NCCL
    restricts ``ncclBroadcast`` to its ring algorithm. On a single-port
    fabric the pipelined ``M/BW`` floor is that of the two-tree [SST09]
    schedule (each tree carries ``M/2``, so a rank's port moves ``M`` per
    direction); a pure binomial root would push ``⌈log₂ G⌉·M`` through its
    port and a lone binary tree ``2M``.

    For that pipelined two-tree form α is charged once per tree level (a
    rank addresses both children in one step; the port limits bytes only).
    In the one-message-per-step model [SST09] works in, the two-tree costs
    about ``2⌈log₂ G⌉·α`` — §3.2, App. C.4.
    """
    if _noop(G):
        return 0.0
    _check_inputs(M, alpha_s, bw_Bps)
    log_G = math.ceil(math.log2(G))
    bw_coeff = 1.0 if pipelined else log_G
    return log_G * alpha_s + bw_coeff * (M / bw_Bps)


def inc_broadcast(M: float, alpha_s: float, bw_Bps: float) -> float:
    """In-network multicast broadcast — ``01_collective_algorithms.md`` §3.3,
    ``04_in_network_collectives.md`` §1.2.

        t = 2·α_switch + M / BW

    Source rank pushes M upstream to the switch (1 hop); switch crossbar
    multicasts to all destination ports concurrently (1 hop). Two hops
    independent of N. ``alpha_s`` is the summed per-tier switch cut-through α
    on one direction (single-switch star: ``α_switch``; k-tier scale-out
    aggregation tree: ``Σ α_tier``).
    """
    _check_inputs(M, alpha_s, bw_Bps)
    return 2 * alpha_s + M / bw_Bps


# ---------------------------------------------------------------------------
# Reduce
# ---------------------------------------------------------------------------


def ring_reduce(
    M: float, G: int, alpha_s: float, bw_Bps: float, pipelined: bool = False
) -> float:
    """Ring (chain) reduce — ``01_collective_algorithms.md`` §4.1.

        non-pipelined (P=1):    t = (G-1)·α + (G-1) · M / BW
        pipelined (P→P*):       t ≈ (G-1)·α + M / BW

    Time-reverse of ring BC with on-chip add at every hop.
    """
    if _noop(G):
        return 0.0
    _check_inputs(M, alpha_s, bw_Bps)
    bw_coeff = 1.0 if pipelined else (G - 1)
    return (G - 1) * alpha_s + bw_coeff * (M / bw_Bps)


def tree_reduce(
    M: float, G: int, alpha_s: float, bw_Bps: float, pipelined: bool = False
) -> float:
    """Binomial tree reduce — ``01_collective_algorithms.md`` §4.2.

        non-pipelined (P=1):    t = ⌈log₂ G⌉·α + ⌈log₂ G⌉ · M / BW
        pipelined (P→P*):       t ≈ ⌈log₂ G⌉·α + M / BW

    Tree dominates ring for standalone Reduce on the pure α-β model (same
    BW floor at log-depth α). MPI libraries ship the tree; NCCL restricts
    ``ncclReduce`` to its ring algorithm.
    """
    if _noop(G):
        return 0.0
    _check_inputs(M, alpha_s, bw_Bps)
    log_G = math.ceil(math.log2(G))
    bw_coeff = 1.0 if pipelined else log_G
    return log_G * alpha_s + bw_coeff * (M / bw_Bps)


def inc_reduce(M: float, alpha_s: float, bw_Bps: float) -> float:
    """In-network reduce (switch ALU) — ``01_collective_algorithms.md`` §4.3,
    ``04_in_network_collectives.md`` §1.1.

        t = 2·α_switch + M / BW

    Each rank pushes V_i upstream (1 hop); switch ALU sums on-chip and
    forwards the single reduced result to the root (1 hop).
    """
    _check_inputs(M, alpha_s, bw_Bps)
    return 2 * alpha_s + M / bw_Bps


# ---------------------------------------------------------------------------
# All-reduce (AR)
# ---------------------------------------------------------------------------


def ring_all_reduce(M: float, G: int, alpha_s: float, bw_Bps: float) -> float:
    """Ring (Patarasuk-Yuan) all-reduce — ``01_collective_algorithms.md`` §5.1.

        t = 2(G-1)·α + 2·(G-1)/G · M / BW

    Already the pipelined asymptote (P=N) by construction — the M/N chunked
    payload bakes pipelining into the derivation, so no ``pipelined`` flag is
    needed. BW coefficient hits the AR floor of 2 as G → ∞.
    """
    if _noop(G):
        return 0.0
    _check_inputs(M, alpha_s, bw_Bps)
    return 2 * (G - 1) * alpha_s + 2 * ((G - 1) / G) * (M / bw_Bps)


def tree_all_reduce(
    M: float,
    G: int,
    alpha_s: float,
    bw_Bps: float,
    pipelined: bool = False,
    multi_port: bool = False,
) -> float:
    """Double binary tree (DBT) all-reduce — ``01_collective_algorithms.md`` §5.2.

    Single-port fabric (default — ``bw_Bps`` is the per-rank port bandwidth,
    as on a star; this is the series convention and the form behind the
    N=512 anchors in ``04_in_network_collectives.md`` §3.1):

        non-pipelined (P=1):    t = 2⌈log₂ G⌉·α + 2⌈log₂ G⌉ · M / BW
        pipelined (P→P*):       t ≈ 2⌈log₂ G⌉·α + 2 · M / BW

    Each rank is interior in one tree and a leaf in the other, so it
    receives ``M/2`` from each of its two children during reduce and ``M/2``
    from each of its two parents during broadcast: ``2M`` in (and ``2M``
    out) through one port. Pipelining removes waiting, not bytes, so the
    BW coefficient floors at 2 — the same dual-touch ``BW_eff = BW/2`` that
    ring AR pays, and the factor INC AR removes.

    α is charged once per tree level per pass — NCCL's tree kernels cover
    all of an interior rank's children in one primitive call. In the
    one-message-per-step model [SST09] works in, the latency term would be
    about ``4⌈log₂ G⌉·α`` (§5.2, App. C.4).

    Multi-port fabric (``multi_port=True`` — every tree edge is its own
    full-BW link, up to 4 per rank: parent and two children in one tree,
    parent in the other): both BW terms halve,

        non-pipelined (P=1):    t = 2⌈log₂ G⌉·α + ⌈log₂ G⌉ · M / BW
        pipelined (P→P*):       t ≈ 2⌈log₂ G⌉·α + M / BW

    which is the per-link accounting of the §5.2 walk-through (reduce and
    broadcast passes run back-to-back).

    NCCL's non-ring AR path. The pipelined forms are *lower bounds* in
    practice — real DBT carries ``c_real ≥ 2`` (single-port) above ``M/BW``
    because of finite pipeline depth and per-step overhead, which is what
    lets ring re-take the crown at large M (§5.3 practice caveat).

    The byte count assumes a rank with two children, i.e. ``G ≥ 4``; for
    ``G = 2`` or ``3`` the closed form overcounts (two ranks need only one
    exchange, ``α + M/BW``).
    """
    if _noop(G):
        return 0.0
    _check_inputs(M, alpha_s, bw_Bps)
    log_G = math.ceil(math.log2(G))
    bw_coeff = 1.0 if pipelined else float(log_G)
    if not multi_port:
        bw_coeff *= 2.0
    return 2 * log_G * alpha_s + bw_coeff * (M / bw_Bps)


def rabenseifner_all_reduce(
    M: float, G: int, alpha_s: float, bw_Bps: float
) -> float:
    """Rabenseifner halving-doubling AR — ``01_collective_algorithms.md`` App. B.2.

        t = 2⌈log₂ G⌉·α + 2·(G-1)/G · M / BW

    Two complementary hypercube passes (recursive halving for RS, recursive
    doubling for AG) with chunk-exponential payloads. Matches ring's BW floor
    with log-depth α — but **not shipped by NCCL** for AR; reference only.
    The schedule pairs ranks cleanly only for power-of-2 G; any other G is
    accepted and costed with ``⌈log₂ G⌉``, which is then a lower bound.
    """
    if _noop(G):
        return 0.0
    _check_inputs(M, alpha_s, bw_Bps)
    log_G = math.ceil(math.log2(G))
    return 2 * log_G * alpha_s + 2 * ((G - 1) / G) * (M / bw_Bps)


def inc_all_reduce(M: float, alpha_s: float, bw_Bps: float) -> float:
    """In-network all-reduce (switch ALU + multicast) —
    ``04_in_network_collectives.md`` §1.4 / §2.

        t = 2·α_switch + M / BW

    The unique INC primitive that lifts BW_eff from BW/2 (software dual-touch
    — ring's ``2(G-1)/G`` and single-port DBT's ``2``) to BW: switch ALU reduces the N inputs in-fabric and the multicast xbar
    replicates the single result to all N output ports, on opposite directions
    of each full-duplex endpoint link. ``alpha_s`` is the summed per-tier
    switch α on one direction (single switch: ``α_switch``; k-tier
    aggregation tree: ``Σ α_tier``); the leading factor of 2 covers the
    reduce-up + multicast-down round trip.
    """
    _check_inputs(M, alpha_s, bw_Bps)
    return 2 * alpha_s + M / bw_Bps


# ---------------------------------------------------------------------------
# All-gather / Reduce-scatter (AG / RS)
# ---------------------------------------------------------------------------


def ring_all_gather(M: float, G: int, alpha_s: float, bw_Bps: float) -> float:
    """Ring all-gather — ``01_collective_algorithms.md`` §6.

        t = (G-1)·α + (G-1)/G · M / BW

    M is the per-rank gathered output (= G · per-rank shard). Already
    pipelined (P=N) like ring AR. AG is exactly Phase 2 of ring AR with no
    reduction; RS is Phase 1 (same formula).
    """
    if _noop(G):
        return 0.0
    _check_inputs(M, alpha_s, bw_Bps)
    return (G - 1) * alpha_s + ((G - 1) / G) * (M / bw_Bps)


def ring_reduce_scatter(M: float, G: int, alpha_s: float, bw_Bps: float) -> float:
    """Ring reduce-scatter — ``01_collective_algorithms.md`` §6.

        t = (G-1)·α + (G-1)/G · M / BW

    M is the per-rank pre-scatter input (= G · per-rank output shard). RS is
    the time-reverse of AG; same wiring, accumulating partial sum on every
    forward instead of overwriting.
    """
    if _noop(G):
        return 0.0
    _check_inputs(M, alpha_s, bw_Bps)
    return (G - 1) * alpha_s + ((G - 1) / G) * (M / bw_Bps)


def recursive_doubling_all_gather(
    M: float, G: int, alpha_s: float, bw_Bps: float
) -> float:
    """Recursive-doubling AG — ``01_collective_algorithms.md`` App. B.4.

        t = ⌈log₂ G⌉·α + (G-1)/G · M / BW

    Hypercube butterfly with doubling chunk size. MPI menus ship this
    alongside ring; NCCL does not. Clean pairings need power-of-2 G; any other
    G is accepted and costed with ``⌈log₂ G⌉``, a lower bound.
    """
    if _noop(G):
        return 0.0
    _check_inputs(M, alpha_s, bw_Bps)
    log_G = math.ceil(math.log2(G))
    return log_G * alpha_s + ((G - 1) / G) * (M / bw_Bps)


def recursive_halving_reduce_scatter(
    M: float, G: int, alpha_s: float, bw_Bps: float
) -> float:
    """Recursive-halving RS — ``01_collective_algorithms.md`` App. B.4.

        t = ⌈log₂ G⌉·α + (G-1)/G · M / BW

    Time-reverse of recursive-doubling AG: hypercube butterfly with halving
    chunk size, accumulating on receive. Clean pairings need power-of-2 G; any
    other G is accepted and costed with ``⌈log₂ G⌉``, a lower bound.
    """
    if _noop(G):
        return 0.0
    _check_inputs(M, alpha_s, bw_Bps)
    log_G = math.ceil(math.log2(G))
    return log_G * alpha_s + ((G - 1) / G) * (M / bw_Bps)


def pat_all_gather(M: float, G: int, alpha_s: float, bw_Bps: float) -> float:
    """Parallel Aggregated Trees AG — ``01_collective_algorithms.md`` App. A,
    referenced as the NCCL 2.23+ scale-out path (1 rank per node).

        t = ⌈log₂ G⌉·α + (G-1)/G · M / BW

    Small-operation regime of PAT (Jeaugey, arXiv:2506.20252): a
    reversed-dimension Bruck schedule — far dimension first, payload
    aggregating per transfer — so the α-β cost equals recursive-doubling AG.
    PAT needs only a logarithmic amount of internal buffering; once the
    per-rank size exceeds the buffer, the schedule degrades toward a linear
    number of full-buffer transfers (the α count grows; not modelled here).
    NCCL 2.23 ships it inter-node at 1 rank per node.
    """
    if _noop(G):
        return 0.0
    _check_inputs(M, alpha_s, bw_Bps)
    log_G = math.ceil(math.log2(G))
    return log_G * alpha_s + ((G - 1) / G) * (M / bw_Bps)


def pat_reduce_scatter(M: float, G: int, alpha_s: float, bw_Bps: float) -> float:
    """PAT reduce-scatter — ``01_collective_algorithms.md`` App. A.

        t = ⌈log₂ G⌉·α + (G-1)/G · M / BW

    Time-reverse of PAT AG (near dimension first); same small-operation
    regime and the same 1-rank-per-node shipping restriction.
    """
    if _noop(G):
        return 0.0
    _check_inputs(M, alpha_s, bw_Bps)
    log_G = math.ceil(math.log2(G))
    return log_G * alpha_s + ((G - 1) / G) * (M / bw_Bps)


def inc_all_gather(M: float, G: int, alpha_s: float, bw_Bps: float) -> float:
    """In-network all-gather — ``04_in_network_collectives.md`` §1.4.

        t = 2·α_switch + (G-1)/G · M / BW

    α-only collapse: software ring AG already runs at BW_eff = BW on a
    full-duplex star, so the switch multicast lifts only the α side from
    ``(G-1)·α`` to ``2·α_switch``. ``alpha_s`` is the summed per-tier switch α
    (one direction).
    """
    if _noop(G):
        return 0.0
    _check_inputs(M, alpha_s, bw_Bps)
    return 2 * alpha_s + ((G - 1) / G) * (M / bw_Bps)


def inc_reduce_scatter(M: float, G: int, alpha_s: float, bw_Bps: float) -> float:
    """In-network reduce-scatter — ``04_in_network_collectives.md`` §1.4.

        t = 2·α_switch + (G-1)/G · M / BW

    Mirror of inc_all_gather: α-only collapse, BW unchanged from software
    ring RS on a full-duplex crossbar. Each rank withholds its own slice and
    adds it locally to the slice it receives, so a port carries ``(G-1)/G · M``.
    """
    if _noop(G):
        return 0.0
    _check_inputs(M, alpha_s, bw_Bps)
    return 2 * alpha_s + ((G - 1) / G) * (M / bw_Bps)


# ---------------------------------------------------------------------------
# All-to-all (A2A)
# ---------------------------------------------------------------------------


def pairwise_a2a(M: float, G: int, alpha_s: float, bw_Bps: float) -> float:
    """Pairwise direct-send A2A — ``01_collective_algorithms.md`` §7.2.

        t = (G-1)·α + (G-1)/G · M / BW

    NCCL default on full-bisection fabrics (fat-tree, Clos, NVSwitch). M is
    the per-rank total A2A payload (G chunks of size M/G each). Workloads
    that run A2A back-to-back (MoE Dispatch + Combine) double both terms
    externally — see ``01_collective_algorithms.md`` §7.2 final paragraph.
    """
    if _noop(G):
        return 0.0
    _check_inputs(M, alpha_s, bw_Bps)
    return (G - 1) * alpha_s + ((G - 1) / G) * (M / bw_Bps)


def ring_relay_a2a(M: float, G: int, alpha_s: float, bw_Bps: float) -> float:
    """Ring relay A2A on a bidirectional ring — ``01_collective_algorithms.md``
    §7.1 (the ``k = 1`` case of ``02_topology_mapping.md`` §3.6).

        t ≈ ⌊G/2⌋·α + (G/8) · M / BW

    Shortest-arc forwarding through intermediate ranks. ``bw_Bps`` is the
    bandwidth of each ring link (a rank has two). The ring's bisection is two
    links per direction and ``G·M/4`` bytes cross it each way, so the busiest
    link carries ``G·M/8`` — the BW term grows with ``G`` and exceeds
    pairwise direct-send's single-port ``(G-1)/G`` from ``G = 8`` on (with
    the ``G/8`` form used here, from ``G = 7``, where the exact odd-``G``
    value ``(G²-1)/(8G)`` ties pairwise at ``6/7``). The α
    term is the longest path (``⌊G/2⌋`` hops) with chunks streamed
    back-to-back — a different convention from ``pairwise_a2a``, which charges
    one α per chunk a rank sends; one α per chunk here would be ``G²/8`` per
    link (32,768 α at ``G = 512``).

    ``G/8`` assumes antipodal chunks are split across both directions (even
    ``G``); a fixed rightward tie-break gives ``(G+2)/8`` — the lockstep
    ``3α + (3/4)·M/BW`` of the §7.1 trace at ``G = 4``. Evaluated as
    ``torus_a2a(M, (G,), ...)``, so ``G = 2`` (one link, coefficient 1/2)
    follows the size-2 rule documented there.
    """
    if _noop(G):
        return 0.0
    return torus_a2a(M, (G,), alpha_s, bw_Bps)


def bruck_a2a(M: float, G: int, alpha_s: float, bw_Bps: float) -> float:
    """Bruck log-round A2A — ``01_collective_algorithms.md`` App. B.5.

        t = ⌈log₂ G⌉·α + ⌈log₂ G⌉/2 · M / BW

    Log-depth latency at the cost of an ``⌈log₂ G⌉/2`` BW coefficient — every
    byte crosses ``log₂ G / 2`` link-hops on average (chunks bounce around
    the hypercube before reaching their final destination). The schedule
    works for any G; when G is not a power of two the rounds ship unequal
    slot counts (at most ``⌊G/2⌋`` chunks each), so the BW term here is an
    upper bound. Reference only; NCCL / RCCL do not ship Bruck.
    """
    if _noop(G):
        return 0.0
    _check_inputs(M, alpha_s, bw_Bps)
    log_G = math.ceil(math.log2(G))
    return log_G * alpha_s + (log_G / 2.0) * (M / bw_Bps)


def inc_a2a(M: float, G: int, alpha_s: float, bw_Bps: float) -> float:
    """Hardware A2A (crossbar scatter-gather) — ``04_in_network_collectives.md`` §1.3.

        t = 2·α_switch + (G-1)/G · M / BW

    A what-if primitive: no vendor documents an all-to-all collective executed
    in a switch (Tomahawk Ultra names AllReduce, Broadcast and AllGather;
    Quantum-X800's SHARPv4 lists an undefined "ScatterGather"; the
    ``MPI_Alltoall`` hardware engine NVIDIA lists is in the ConnectX-8
    adapter, not the switch). It would collapse
    software A2A's (G-1) endpoint-driven scheduling rounds into one
    switch-driven transaction. Per-rank wire-side bytes are unchanged from
    software pairwise (the switch routes verbatim — no aggregation, no
    replication), so the BW term stays at the per-port bound.

    ``alpha_s`` is ``α_switch``; the factor of 2 is the same one-hop-in,
    one-hop-out traversal every INC primitive in this module pays.

    No hardware A2A is documented on NVSwitch (NVL72) or Quantum-X800; software
    pairwise is the only documented A2A path on those fabrics.
    """
    if _noop(G):
        return 0.0
    _check_inputs(M, alpha_s, bw_Bps)
    return 2 * alpha_s + ((G - 1) / G) * (M / bw_Bps)


# ---------------------------------------------------------------------------
# Torus / k-D mesh primitives (single-tier, dim-decomposed)
# ---------------------------------------------------------------------------


def torus_all_reduce(
    M: float, dims: Sequence[int], alpha_s: float, bw_Bps: float
) -> float:
    """k-D torus dim-decomposed ring AR — ``02_topology_mapping.md`` §3.4.

        t = 2·Σ(d_i - 1)·α + 2·(N-1)/N · M / BW,    N = ∏ d_i

    Latency telescopes from flat ring's ``2(N-1)·α`` to ``2·Σ(d_i-1)·α``;
    BW coefficient stays at ring's ``2(N-1)/N`` floor (per-dim chunks
    telescope cleanly across phases). Reduces to ring AR for ``dims=(N,)``.

    Costs the ideal dim-aligned schedule. Worst-case group misalignment is a
    dispatch-layer concern (see ``02_topology_mapping.md`` §5.2, item 2).
    """
    dims = _dims(dims)
    N = _prod(dims) if dims else 0
    if N <= 1:
        return 0.0
    _check_inputs(M, alpha_s, bw_Bps)
    hops = sum(d - 1 for d in dims)
    return 2 * hops * alpha_s + 2 * ((N - 1) / N) * (M / bw_Bps)


def torus_all_gather(
    M: float, dims: Sequence[int], alpha_s: float, bw_Bps: float
) -> float:
    """k-D torus dim-decomposed ring AG — ``02_topology_mapping.md`` §3.5.

        t = Σ(d_i - 1)·α + (N - 1)/N · M / BW,    N = ∏ d_i

    Half of torus AR. M is the per-rank gathered output.
    """
    dims = _dims(dims)
    N = _prod(dims) if dims else 0
    if N <= 1:
        return 0.0
    _check_inputs(M, alpha_s, bw_Bps)
    hops = sum(d - 1 for d in dims)
    return hops * alpha_s + ((N - 1) / N) * (M / bw_Bps)


def torus_reduce_scatter(
    M: float, dims: Sequence[int], alpha_s: float, bw_Bps: float
) -> float:
    """k-D torus dim-decomposed ring RS — ``02_topology_mapping.md`` §3.5.

        t = Σ(d_i - 1)·α + (N - 1)/N · M / BW,    N = ∏ d_i

    Time-reverse of torus AG. M is the per-rank pre-scatter input.
    """
    dims = _dims(dims)
    N = _prod(dims) if dims else 0
    if N <= 1:
        return 0.0
    _check_inputs(M, alpha_s, bw_Bps)
    hops = sum(d - 1 for d in dims)
    return hops * alpha_s + ((N - 1) / N) * (M / bw_Bps)


def torus_a2a(
    M: float,
    dims: Sequence[int],
    alpha_s: float,
    bw_Bps: float,
    wraparound: bool = True,
) -> float:
    """Bisection-bound A2A on k-D torus / k-D mesh —
    ``02_topology_mapping.md`` §3.6 (torus) / §4.2 (mesh).

    Wraparound torus (``wraparound=True``):

        diam = Σ ⌊d_i / 2⌋
        t ≈ diam·α + (d_max / 8) · M / BW

    The min-bisection severs ``2N/d_max`` links; cross-cut traffic is
    ``N·M/4`` per direction, so each cut link carries ``d_max·M/8`` one way.

    k-D mesh (``wraparound=False``):

        diam = Σ (d_i - 1)
        t ≈ diam·α + (d_max / 4) · M / BW

    Wraparound edges missing → bisection cut halves → cut links carry 2×
    the bytes. Diameter also changes from ``Σ⌊d_i/2⌋`` (torus) to
    ``Σ(d_i-1)`` (open-line mesh).

    Only ``d_max`` (not N) scales the BW term: asymmetric layouts pay
    disproportionately. With ``wraparound=True`` the coefficient is
    ``d_max/8`` — ``1`` at ``8×8×8`` (matching star pairwise's ``≈ M/BW``),
    ``2`` at ``16³``, ``0.5`` at ``4³``.

    A dim of size 2 has no distinct wraparound link (it coincides with the
    direct link), so cutting across it severs only ``N/2`` links and that dim
    contributes ``d_i/4 = 1/2`` instead of ``d_i/8``. The BW coefficient is
    therefore the worst cut over dims, ``max_i c_i`` with ``c_i = d_i/8`` for
    ``d_i ≥ 3`` and ``1/2`` for ``d_i = 2`` — which equals ``d_max/8``
    whenever ``d_max ≥ 4``. For odd ``d`` the exact per-dim value is
    ``(d²-1)/(8d)`` (``(d²-1)/(4d)`` on the mesh); the ``≈`` covers it.

    M is the per-rank total A2A payload (N chunks of size M/N). α is charged
    per hop of the longest path (chunks streamed back to back), not per chunk;
    one α per chunk on a cut link would be ``N·d_max/8`` (512 α at 8×8×8,
    against the 12 charged).
    """
    dims = _dims(dims)
    N = _prod(dims) if dims else 0
    if N <= 1:
        return 0.0
    _check_inputs(M, alpha_s, bw_Bps)
    if wraparound:
        diam = sum(d // 2 for d in dims)
        coeff = max(d / 8.0 if d >= 3 else d / 4.0 for d in dims if d > 1)
    else:
        diam = sum(d - 1 for d in dims)
        coeff = max(dims) / 4.0
    return diam * alpha_s + coeff * (M / bw_Bps)


def torus_broadcast(
    M: float,
    dims: Sequence[int],
    alpha_s: float,
    bw_Bps: float,
    wraparound: bool = True,
    pipelined: bool = False,
) -> float:
    """k-D torus / k-D mesh broadcast — ``02_topology_mapping.md`` §3.2 / §4.2.

    Wraparound torus (bidirectional ring per dim):

        non-pipelined:  t = Σ⌊d_i/2⌋·α + Σ⌊d_i/2⌋ · M / BW
        pipelined:      t ≈ Σ⌊d_i/2⌋·α + M / BW

    k-D mesh (open-line per dim, unidirectional from end):

        non-pipelined:  t = Σ(d_i-1)·α + Σ(d_i-1) · M / BW
        pipelined:      t ≈ Σ(d_i-1)·α + M / BW

    Pipelined form hits the ``M/BW`` ceiling (``02_topology_mapping.md`` §5.1
    BC row), and is the form the specification tabulates. The non-pipelined
    form is its literal P=1 counterpart: one full-``M`` step per hop of the
    longest path.
    """
    dims = _dims(dims)
    N = _prod(dims) if dims else 0
    if N <= 1:
        return 0.0
    _check_inputs(M, alpha_s, bw_Bps)
    diam = sum(d // 2 for d in dims) if wraparound else sum(d - 1 for d in dims)
    bw_coeff = 1.0 if pipelined else diam
    return diam * alpha_s + bw_coeff * (M / bw_Bps)


def torus_reduce(
    M: float,
    dims: Sequence[int],
    alpha_s: float,
    bw_Bps: float,
    wraparound: bool = True,
    pipelined: bool = False,
) -> float:
    """k-D torus / k-D mesh reduce — time-reverse of torus_broadcast,
    ``02_topology_mapping.md`` §3.3 / §4.2.

    Same α-β cost as torus_broadcast (sink instead of source).
    """
    return torus_broadcast(M, dims, alpha_s, bw_Bps, wraparound, pipelined)


# ---------------------------------------------------------------------------
# Hierarchical composition (multi-tier Clos / fat-tree)
# ---------------------------------------------------------------------------


def hierarchical_all_reduce(
    t_rs_inner: float,
    t_ar_outer: float,
    t_ag_inner: float,
) -> float:
    """Hierarchical AR composition — ``03_hierarchical_topologies.md`` §2.1.

        AR ≡ inner RS → outer sub-AR → inner AG

    The outer sub-AR ships the *telescoped* payload ``M·R/N`` (M = per-rank
    full vector, R = number of outer groups, N = total ranks). Caller
    computes each phase cost using the per-tier (α, BW) and an algorithm of
    choice (ring, DBT, INC, torus dim-decomp, …).

    For convenience helpers, see ``hierarchical_all_reduce_ring_ring``.
    """
    return t_rs_inner + t_ar_outer + t_ag_inner


def hierarchical_all_reduce_ring_ring(
    M: float,
    N: int,
    R: int,
    alpha_inner: float,
    bw_inner: float,
    alpha_outer: float,
    bw_outer: float,
) -> float:
    """Hierarchical AR with ring at both tiers —
    ``03_hierarchical_topologies.md`` §2.1 (NVL72+IB SuperPOD case study).

    R outer groups × (N/R) inner ranks each. M is the per-rank full vector.
    Outer phase ships the telescoped payload ``M·R/N`` per the §2.1
    derivation. Reduces to flat ring AR when ``R = 1`` or ``N = R``.

        α:  2(N/R - 1)·α_inner + 2(R - 1)·α_outer
        BW: 2(N - R)/N · M/BW_inner + 2(R - 1)/N · M/BW_outer

    ``R`` must divide ``N``.
    """
    if _noop(N):
        return 0.0
    _inner_size(N, R)
    if R <= 1:
        return ring_all_reduce(M, N, alpha_inner, bw_inner)
    if R >= N:
        return ring_all_reduce(M, N, alpha_outer, bw_outer)
    n_inner = _inner_size(N, R)
    payload_outer = M * R / N
    rs = ring_reduce_scatter(M, n_inner, alpha_inner, bw_inner)
    ar = ring_all_reduce(payload_outer, R, alpha_outer, bw_outer)
    ag = ring_all_gather(M, n_inner, alpha_inner, bw_inner)
    return rs + ar + ag


def hierarchical_all_gather(
    t_ag_outer: float,
    t_ag_inner: float,
) -> float:
    """Hierarchical AG composition — ``03_hierarchical_topologies.md`` §2.1
    summary table.

        AG ≡ outer AG → inner AG

    The AG half of hierarchical AR. The outer phase gathers across the ``R``
    groups first, while each rank still holds only its ``M/N`` shard, so the
    slow outer tier carries the telescoped payload ``M·R/N``; the inner phase
    then gathers the full ``M`` on the fast tier:

        t = t_AG,outer(R, M·R/N) + t_AG,inner(N/R, M)

    (second argument = per-rank gathered output of that phase). Running the
    phases the other way round is still correct but ships ``(R-1)/R · M``
    over the outer tier.
    """
    return t_ag_outer + t_ag_inner


def hierarchical_reduce_scatter(
    t_rs_inner: float,
    t_rs_outer: float,
) -> float:
    """Hierarchical RS composition — ``03_hierarchical_topologies.md`` §2.1.

        RS ≡ inner RS → outer RS

    The RS half of hierarchical AR (time-reverse of hierarchical AG): the
    inner phase shrinks each rank's holding from ``M`` to ``M·R/N`` on the
    fast tier before anything crosses the outer tier:

        t = t_RS,inner(N/R, M) + t_RS,outer(R, M·R/N)
    """
    return t_rs_inner + t_rs_outer


def hierarchical_all_gather_ring_ring(
    M: float,
    N: int,
    R: int,
    alpha_inner: float,
    bw_inner: float,
    alpha_outer: float,
    bw_outer: float,
) -> float:
    """Hierarchical AG with ring at both tiers —
    ``03_hierarchical_topologies.md`` §2.1.

        α:  (N/R - 1)·α_inner + (R - 1)·α_outer
        BW: (N - R)/N · M/BW_inner + (R - 1)/N · M/BW_outer

    M is the per-rank gathered output. Exactly half of
    ``hierarchical_all_reduce_ring_ring``; reduces to flat ring AG when
    ``R = 1`` or ``N = R``. ``R`` must divide ``N``.
    """
    if _noop(N):
        return 0.0
    _inner_size(N, R)
    if R <= 1:
        return ring_all_gather(M, N, alpha_inner, bw_inner)
    if R >= N:
        return ring_all_gather(M, N, alpha_outer, bw_outer)
    n_inner = _inner_size(N, R)
    outer = ring_all_gather(M * R / N, R, alpha_outer, bw_outer)
    inner = ring_all_gather(M, n_inner, alpha_inner, bw_inner)
    return hierarchical_all_gather(outer, inner)


def hierarchical_reduce_scatter_ring_ring(
    M: float,
    N: int,
    R: int,
    alpha_inner: float,
    bw_inner: float,
    alpha_outer: float,
    bw_outer: float,
) -> float:
    """Hierarchical RS with ring at both tiers —
    ``03_hierarchical_topologies.md`` §2.1.

    Time-reverse of ``hierarchical_all_gather_ring_ring``; same cost. M is
    the per-rank pre-scatter input. ``R`` must divide ``N``.
    """
    if _noop(N):
        return 0.0
    _inner_size(N, R)
    if R <= 1:
        return ring_reduce_scatter(M, N, alpha_inner, bw_inner)
    if R >= N:
        return ring_reduce_scatter(M, N, alpha_outer, bw_outer)
    n_inner = _inner_size(N, R)
    inner = ring_reduce_scatter(M, n_inner, alpha_inner, bw_inner)
    outer = ring_reduce_scatter(M * R / N, R, alpha_outer, bw_outer)
    return hierarchical_reduce_scatter(inner, outer)


# ---------------------------------------------------------------------------
# Optical circuit switching (06_optical_circuit_switching.md)
# ---------------------------------------------------------------------------
# A held circuit is a direct duplex link between two transceivers. A rank (or
# a block of ranks behind a packet switch) has ``ports`` transceivers of
# ``bw_Bps`` each, so its budget is split over the partners it is wired to.
# Changing the pairing darkens the ports involved for ``t_reconf_s``.


def _positive_int(x, what: str) -> int:
    if isinstance(x, bool) or not _whole(x) or x < 1:      # a bare True is a misplaced flag, not a count of one
        raise ValueError(f"{what} must be a positive integer, got {x!r}")
    return int(x)


def _check_reconf(t_reconf_s: float) -> None:
    if not _all(t_reconf_s >= 0):
        raise ValueError(f"reconfiguration time must be non-negative, got {t_reconf_s!r}")


def circuit_bw(
    ports: int,
    port_bw_Bps: float,
    wired: int,
    used: int = 1,
    sharers: int = 1,
    cap_Bps: Optional[float] = None,
) -> float:
    """Bandwidth one participant gets on a circuit fabric —
    ``06_optical_circuit_switching.md`` §2.1, §2.5.

        BW = min( cap,  used · ⌊ports / wired⌋ · b / sharers )

    ``ports`` transceivers of ``port_bw_Bps`` (= b) each are spread evenly
    over ``wired`` partners, ``⌊ports / wired⌋`` circuits per partner (ports
    left over stay dark). A schedule that drives ``used`` of those partners at
    the same moment gets ``used`` times one partner's rate. ``sharers`` is the
    number of participants that use the same circuits at that moment (1 for a
    rank that owns its ports; the ranks per block when the ports are a
    block's uplinks), and ``cap_Bps`` an optional per-participant limit such
    as its own NIC rate.

    Examples, each giving the bandwidth its cost function takes:

    - one-way ring (``ring_*``): ``wired=2`` — one neighbour's circuits, half
      the budget, because circuits are duplex and the predecessor's ports
      only receive;
    - two-way ring (``two_way_ring_*``): ``wired=2, used=2`` — the whole
      budget ``B``;
    - two-way torus of ``D`` dimensions (``two_way_torus_*``):
      ``wired=2·D, used=2`` — both neighbours of one dimension;
    - mesh (``direct_exchange_*``): ``wired=G−1`` — **one pair**; ``used`` stays
      1 because those functions take ``BW_pair``, not the budget;
    - hypercube or one-way torus: ``wired`` = the number of neighbours.

    A ring of two ranks is one pair holding every port: use ``wired=1`` for
    ``G = 2``, in both ring forms. The function does not know ``G`` and cannot
    check this.
    """
    ports = _positive_int(ports, "ports")
    wired = _positive_int(wired, "wired")
    used = _positive_int(used, "used")
    sharers = _positive_int(sharers, "sharers")
    if used > wired:
        raise ValueError(f"used={used} partners cannot exceed wired={wired}")
    if wired > ports:
        raise ValueError(f"wired={wired} partners need at least that many ports, got {ports}")
    if not _all(port_bw_Bps > 0):
        raise ValueError(f"bandwidth must be positive, got {port_bw_Bps!r}")
    bw = used * (ports // wired) * port_bw_Bps / sharers
    if cap_Bps is not None:
        if not _all(cap_Bps > 0):
            raise ValueError(f"bandwidth cap must be positive, got {cap_Bps!r}")
        if hasattr(bw, "clip"):                 # an array of rates
            bw = bw.clip(max=cap_Bps)
        elif hasattr(cap_Bps, "clip"):          # a scalar rate, an array of caps
            bw = cap_Bps.clip(max=bw)
        else:
            bw = min(bw, cap_Bps)
    return bw


def two_way_ring_reduce_scatter(
    M: float, G: int, alpha_s: float, bw_Bps: float
) -> float:
    """Reduce-scatter on a ring driven in both directions —
    ``06_optical_circuit_switching.md`` §2.2.

        t = ⌊G/2⌋·α_link + (G−1)/G · M / B

    The partial sum of shard ``j`` is built along the two arcs that end at
    rank ``j``, so a shard travels at most half-way round: ``⌊G/2⌋`` steps,
    each moving one ``M/G`` shard per direction at ``B/2`` (for even ``G`` the
    rank opposite ``j`` sends half of its shard each way, so the first step
    moves half a shard). ``bw_Bps`` is the rank's **whole budget** ``B``, half
    of it wired to each ring neighbour (``2·⌊p/2⌋·b`` for ``p`` ports of rate
    ``b``, not ``p·b`` when ``p`` is odd; for ``G = 2`` the two neighbours are
    one rank and the pair holds all ``p`` ports); compare
    ``ring_reduce_scatter``, which sends one way and so gets ``B/2`` on the
    same wiring.
    """
    if _noop(G):
        return 0.0
    _check_inputs(M, alpha_s, bw_Bps)
    return (int(G) // 2) * alpha_s + (G - 1) / G * M / bw_Bps


def two_way_ring_all_gather(
    M: float, G: int, alpha_s: float, bw_Bps: float
) -> float:
    """All-gather on a ring driven in both directions —
    ``06_optical_circuit_switching.md`` §2.2.

        t = ⌊G/2⌋·α_link + (G−1)/G · M / B

    Mirror image of ``two_way_ring_reduce_scatter``: every shard spreads both
    ways from its owner. ``bw_Bps`` is the rank's whole budget ``B``.
    """
    if _noop(G):
        return 0.0
    _check_inputs(M, alpha_s, bw_Bps)
    return (int(G) // 2) * alpha_s + (G - 1) / G * M / bw_Bps


def two_way_ring_all_reduce(
    M: float, G: int, alpha_s: float, bw_Bps: float
) -> float:
    """All-reduce as two-way ring reduce-scatter + two-way ring all-gather —
    ``06_optical_circuit_switching.md`` §2.2.

        t = 2·⌊G/2⌋·α_link + 2(G−1)/G · M / B

    ``ring_all_reduce``'s BW term at the whole budget, with about half its
    latency steps (``2⌊G/2⌋`` against ``2(G−1)``). ``bw_Bps`` is the rank's
    whole budget ``B``. For ``G = 2`` this is two steps of half a vector
    each, the same count as ``ring_all_reduce``; one exchange of whole
    vectors would save one ``α_link``.
    """
    if _noop(G):
        return 0.0
    _check_inputs(M, alpha_s, bw_Bps)
    return 2 * (int(G) // 2) * alpha_s + 2 * (G - 1) / G * M / bw_Bps


def two_way_torus_reduce_scatter(
    M: float, dims: Sequence[int], alpha_s: float, bw_Bps: float
) -> float:
    """Reduce-scatter on a torus, one dimension at a time, each dimension's
    ring driven in both directions — ``06_optical_circuit_switching.md`` §2.2.

        t = Σ⌊d_i/2⌋·α_link + (N−1)/N · M / BW_dim,    N = ∏ d_i

    ``two_way_ring_reduce_scatter`` applied to each dimension in turn, on a
    payload that shrinks by ``d_i`` after dimension ``i``; the BW terms add up
    to ``(N−1)/N`` in any order. ``bw_Bps`` is **one dimension's budget**
    ``BW_dim``, the circuits to both neighbours in that dimension, the same in
    every dimension: ``circuit_bw(ports, b, wired=2·D, used=2)`` for ``D``
    dimensions. It is twice the one-link rate ``torus_reduce_scatter`` takes.
    A dimension of two ranks is one pair that holds the circuits of both
    directions. Only one dimension carries data at a time. For
    ``dims=(G,)`` this is ``two_way_ring_reduce_scatter``.
    """
    dims = _dims(dims)
    N = _prod(dims) if dims else 0
    if N <= 1:
        return 0.0
    _check_inputs(M, alpha_s, bw_Bps)
    return sum(d // 2 for d in dims) * alpha_s + (N - 1) / N * M / bw_Bps


def two_way_torus_all_gather(
    M: float, dims: Sequence[int], alpha_s: float, bw_Bps: float
) -> float:
    """All-gather on a torus, one dimension at a time, each dimension's ring
    driven in both directions — ``06_optical_circuit_switching.md`` §2.2.

        t = Σ⌊d_i/2⌋·α_link + (N−1)/N · M / BW_dim,    N = ∏ d_i

    Mirror image of ``two_way_torus_reduce_scatter``. M is the per-rank
    gathered output; ``bw_Bps`` is one dimension's budget, both neighbours.
    """
    dims = _dims(dims)
    N = _prod(dims) if dims else 0
    if N <= 1:
        return 0.0
    _check_inputs(M, alpha_s, bw_Bps)
    return sum(d // 2 for d in dims) * alpha_s + (N - 1) / N * M / bw_Bps


def two_way_torus_all_reduce(
    M: float, dims: Sequence[int], alpha_s: float, bw_Bps: float
) -> float:
    """All-reduce as two-way torus reduce-scatter + two-way torus all-gather —
    ``06_optical_circuit_switching.md`` §2.2.

        t = 2·Σ⌊d_i/2⌋·α_link + 2(N−1)/N · M / BW_dim,    N = ∏ d_i

    ``torus_all_reduce`` prices the same wiring with each ring sending one
    way: ``2·Σ(d_i−1)`` steps at half this rate. ``bw_Bps`` is one
    dimension's budget, both neighbours.
    """
    dims = _dims(dims)
    N = _prod(dims) if dims else 0
    if N <= 1:
        return 0.0
    _check_inputs(M, alpha_s, bw_Bps)
    return 2 * sum(d // 2 for d in dims) * alpha_s + 2 * (N - 1) / N * M / bw_Bps


def direct_exchange_reduce_scatter(
    M: float, G: int, alpha_s: float, bw_Bps: float
) -> float:
    """Reduce-scatter in one step on a wired mesh —
    ``06_optical_circuit_switching.md`` §2.3.

        t = α_link + (M/G) / BW_pair

    Every rank holds circuits to all ``G − 1`` peers and sends shard ``j`` to
    rank ``j`` on all of them at once. ``bw_Bps`` is the bandwidth of **one
    pair** (its circuits × the rate of one circuit), not the rank's budget;
    with the budget ``B`` spread evenly, ``BW_pair = B/(G−1)`` and the BW term
    is ``(G−1)/G · M/B``. One α is charged because each circuit has its own
    transceiver (a multi-port fabric).
    """
    if _noop(G):
        return 0.0
    _check_inputs(M, alpha_s, bw_Bps)
    return alpha_s + (M / G) / bw_Bps


def direct_exchange_all_gather(
    M: float, G: int, alpha_s: float, bw_Bps: float
) -> float:
    """All-gather in one step on a wired mesh —
    ``06_optical_circuit_switching.md`` §2.3.

        t = α_link + (M/G) / BW_pair

    Every rank sends its own shard (``M/G``) to all ``G − 1`` peers at once.
    ``bw_Bps`` is the bandwidth of one pair.
    """
    if _noop(G):
        return 0.0
    _check_inputs(M, alpha_s, bw_Bps)
    return alpha_s + (M / G) / bw_Bps


def direct_exchange_all_reduce(
    M: float, G: int, alpha_s: float, bw_Bps: float
) -> float:
    """All-reduce as direct reduce-scatter + direct all-gather —
    ``06_optical_circuit_switching.md`` §2.3.

        t = 2·α_link + 2·(M/G) / BW_pair

    With the budget ``B`` spread evenly over ``G − 1`` peers this is
    ``2·α_link + 2(G−1)/G · M/B``: ring all-reduce's BW term at the full
    budget, in two steps. ``bw_Bps`` is the bandwidth of one pair.
    """
    if _noop(G):
        return 0.0
    _check_inputs(M, alpha_s, bw_Bps)
    return 2 * alpha_s + 2 * (M / G) / bw_Bps


def direct_exchange_a2a(M: float, G: int, alpha_s: float, bw_Bps: float) -> float:
    """All-to-all in one step on a wired mesh —
    ``06_optical_circuit_switching.md`` §2.3.

        t = α_link + (M/G) / BW_pair

    Every rank sends chunk ``j`` (``M/G``) to rank ``j`` on its own circuits,
    all at once. ``bw_Bps`` is the bandwidth of one pair.
    """
    if _noop(G):
        return 0.0
    _check_inputs(M, alpha_s, bw_Bps)
    return alpha_s + (M / G) / bw_Bps


def direct_exchange_broadcast(
    M: float, G: int, alpha_s: float, bw_Bps: float, pipelined: bool = False
) -> float:
    """Broadcast in two steps on a wired mesh (scatter, then exchange) —
    ``06_optical_circuit_switching.md`` §2.3.

        t = 2·α_link + 2·(M/G) / BW_pair              (G ≥ 3)
        t = 2·α_link +    (M/(G−1)) / BW_pair          (pipelined, P → P*)

    The root cuts ``M`` into ``G`` pieces, keeps piece 0 and sends piece ``j``
    to peer ``j``; in the second step each peer sends its piece to the other
    ``G − 2`` and the root sends piece 0 to all of them. With the budget ``B``
    spread evenly the BW term is ``2(G−1)/G · M/B``. The ``pipelined`` form
    cuts ``M`` into ``G − 1`` pieces, one per peer, and each peer forwards its
    piece while it is still arriving: the two steps overlap and the term is
    ``M/B``, the rate at which the root can emit. For ``G = 2`` there is one
    step: ``α_link + M / BW_pair``. ``bw_Bps`` is the bandwidth of one pair.
    """
    if _noop(G):
        return 0.0
    _check_inputs(M, alpha_s, bw_Bps)
    if G == 2:
        return alpha_s + M / bw_Bps
    if pipelined:
        return 2 * alpha_s + (M / (G - 1)) / bw_Bps
    return 2 * alpha_s + 2 * (M / G) / bw_Bps


def direct_exchange_reduce(
    M: float, G: int, alpha_s: float, bw_Bps: float, pipelined: bool = False
) -> float:
    """Reduce in two steps on a wired mesh (exchange, then gather) —
    ``06_optical_circuit_switching.md`` §2.3.

        t = 2·α_link + 2·(M/G) / BW_pair              (G ≥ 3)
        t = 2·α_link +    (M/(G−1)) / BW_pair          (pipelined, P → P*)

    Time-reverse of ``direct_exchange_broadcast``: every rank sends piece
    ``j`` of its vector to rank ``j`` (the root takes piece 0); each other
    rank reduces what it received and sends the result to the root. For
    ``G = 2``: ``α_link + M / BW_pair``.
    """
    if _noop(G):
        return 0.0
    _check_inputs(M, alpha_s, bw_Bps)
    if G == 2:
        return alpha_s + M / bw_Bps
    if pipelined:
        return 2 * alpha_s + (M / (G - 1)) / bw_Bps
    return 2 * alpha_s + 2 * (M / G) / bw_Bps


def attach_time(
    S: float,
    alpha_s: float,
    bw_Bps: float,
    t_reconf_s: float,
    read_fraction: float = 1.0,
) -> float:
    """Reach ``S`` bytes held elsewhere by moving a circuit to them —
    ``06_optical_circuit_switching.md`` §3.3.

        t = t_R + α_link + f · S / BW_circuit

    ``t_reconf_s`` (= t_R) is the dark time of the rewired ports, ``bw_Bps``
    the bandwidth of the new circuits, and ``read_fraction`` (= f, in [0, 1])
    the share of the block that then has to cross them: 1 when it is read in
    full, 0 when it is used where it lies. Compare with moving the bytes over
    the links that already exist (``p2p_hop``, or the relay form of §3.3).
    With ``t_reconf_s = 0`` and ``read_fraction = 1`` (a circuit already in
    place, the block read in full) this is ``p2p_hop`` over the circuit.
    """
    _check_inputs(S, alpha_s, bw_Bps)
    _check_reconf(t_reconf_s)
    if not _all(read_fraction >= 0) or not _all(read_fraction <= 1):
        raise ValueError(f"read_fraction must be in [0, 1], got {read_fraction!r}")
    return t_reconf_s + alpha_s + read_fraction * S / bw_Bps


def attach_win_range_bytes(
    t_reconf_s: float,
    alpha_s: float,
    path_bw_Bps: float,
    circuit_bw_Bps: float,
    hops: int = 1,
    read_fraction: float = 1.0,
) -> tuple[float, float]:
    """Block sizes for which moving the circuit beats moving the bytes —
    ``06_optical_circuit_switching.md`` §3.3.

        move:    t = h·α_link + S / BW_path
        attach:  t = t_R + α_link + f·S / BW_circuit
        attach is faster when   S · ( 1/BW_path − f/BW_circuit )  >  t_R − (h−1)·α_link

    Returns ``(low, high)``: attaching is strictly faster for ``low < S <
    high`` (and for an empty block too when ``t_R < (h−1)·α_link``), and
    ``(inf, inf)`` when it never is. With ``g = 1/BW_path −
    f/BW_circuit`` (seconds saved per byte) and ``d = t_R − (h−1)·α_link``
    (the head start the move has):

        g > 0            (max(0, d/g), inf)    large blocks favour attaching
        g = 0,  d < 0    (0, inf)              equal rates, the saved hops decide
        g < 0,  d < 0    (0, d/g)              a slower circuit wins on small blocks only
        otherwise        (inf, inf)            never

    ``g`` counts as zero when the two per-byte times agree to one part in
    10¹², so that ``f·BW_path = BW_circuit`` is the equal-rate case whatever
    the rounding of the division, and ``d`` counts as zero when ``t_R`` and
    ``(h−1)·α_link`` agree to the same precision. Scalar arguments only.
    """
    _check_inputs(0.0, alpha_s, path_bw_Bps)
    _check_inputs(0.0, alpha_s, circuit_bw_Bps)
    _check_reconf(t_reconf_s)
    hops = _positive_int(hops, "hops")
    if not 0 <= read_fraction <= 1:
        raise ValueError(f"read_fraction must be in [0, 1], got {read_fraction!r}")
    if alpha_s == math.inf:
        raise ValueError("latency must be finite: both costs are unbounded and there is no range")
    per_byte_path, per_byte_circuit = 1.0 / path_bw_Bps, read_fraction / circuit_bw_Bps
    gain_per_byte = per_byte_path - per_byte_circuit
    if abs(gain_per_byte) <= 1e-12 * max(per_byte_path, per_byte_circuit):
        gain_per_byte = 0.0          # equal up to rounding: f·BW_path = BW_circuit
    relay_latency = (hops - 1) * alpha_s
    head_start = t_reconf_s - relay_latency
    if math.isfinite(head_start) and abs(head_start) <= 1e-12 * max(t_reconf_s, relay_latency):
        head_start = 0.0             # equal up to rounding: t_R = (h−1)·α_link
    if gain_per_byte > 0:
        return max(0.0, head_start / gain_per_byte), math.inf
    if head_start < 0:
        return 0.0, (math.inf if gain_per_byte == 0 else head_start / gain_per_byte)
    return math.inf, math.inf


def attach_break_even_bytes(
    t_reconf_s: float,
    alpha_s: float,
    path_bw_Bps: float,
    circuit_bw_Bps: float,
    hops: int = 1,
    read_fraction: float = 1.0,
) -> float:
    """Smallest block for which moving the circuit beats moving the bytes —
    ``06_optical_circuit_switching.md`` §3.3.

        S* = ( t_R − (h−1)·α_link ) / ( 1/BW_path − f/BW_circuit )

    The lower end of ``attach_win_range_bytes``: ``S*`` in the usual case,
    ``0.0`` when attaching is already faster for an empty block, and
    ``math.inf`` when it never is. Attaching then wins for every larger
    block, except in the corner where the circuit is slower per byte and only
    the saved hops favour it; there the range also has an upper end, which
    ``attach_win_range_bytes`` returns. Scalar arguments only.
    """
    return attach_win_range_bytes(
        t_reconf_s, alpha_s, path_bw_Bps, circuit_bw_Bps, hops, read_fraction
    )[0]


_REWIRED = {
    "recursive_doubling_all_gather": recursive_doubling_all_gather,
    "recursive_halving_reduce_scatter": recursive_halving_reduce_scatter,
    "rabenseifner_all_reduce": rabenseifner_all_reduce,
    "bruck_a2a": bruck_a2a,
}


def _known_algorithm(algorithm: str) -> None:
    if algorithm not in _REWIRED:
        raise ValueError(f"unknown algorithm {algorithm!r}; choose from {sorted(_REWIRED)}")


def _log_steps(G: int) -> int:
    return math.ceil(math.log2(G))


def _step_partners(algorithm: str, G: int) -> list[frozenset]:
    """Partners a rank needs wired at each step, as labels that are the same
    for every rank (a hypercube dimension, or a shift modulo ``G`` for Bruck).
    Which dimension a label names does not matter to the counts, only the
    order in which the labels recur."""
    _known_algorithm(algorithm)
    s = _log_steps(G)
    up = [frozenset([d]) for d in range(s)]
    if algorithm == "recursive_doubling_all_gather":
        return up
    if algorithm == "recursive_halving_reduce_scatter":
        return up[::-1]
    if algorithm == "rabenseifner_all_reduce":
        return up[::-1] + up
    # Bruck: send to i + 2^d, receive from i − 2^d. Partners are named by their shift
    # modulo G, so the two coincide when 2·2^d = G, and partners of different steps
    # coincide when 2^d + 2^e = G (possible only when G is not a power of two).
    return [frozenset([2 ** d % G, -(2 ** d) % G]) for d in range(s)]


def _step_payloads(algorithm: str, M: float, G: int) -> list[float]:
    """Bytes a rank sends at each step (power-of-two ``G``)."""
    s = _log_steps(G)
    up = [M * 2 ** d / G for d in range(s)]               # M/G, 2M/G, …, M/2
    if algorithm == "recursive_doubling_all_gather":
        return up
    if algorithm == "recursive_halving_reduce_scatter":
        return up[::-1]
    if algorithm == "rabenseifner_all_reduce":
        return up[::-1] + up
    return [M / 2.0] * s


def _slots(ports: int, circuits_per_partner: int) -> int:
    ports = _positive_int(ports, "ports")
    k = _positive_int(circuits_per_partner, "circuits_per_partner")
    if k > ports:
        raise ValueError(f"circuits_per_partner={k} exceeds ports={ports}")
    return ports // k


def reconfigurations_needed(
    algorithm: str,
    G: int,
    ports: int,
    circuits_per_partner: int = 1,
    preconfigured: bool = True,
) -> int:
    """Fewest rewirings a logarithmic-step algorithm needs on ``ports`` ports
    — ``06_optical_circuit_switching.md`` §4.2.

    A configuration holds ``w = ⌊ports / k⌋`` partners with ``k =
    circuits_per_partner`` circuits each; a step can run when its partners are
    wired. The count is the number of configurations that cover the steps in
    order, less one when the first is set before the collective starts
    (``preconfigured``):

        recursive doubling / halving:   ⌈s / w⌉ − 1          s = ⌈log₂ G⌉
        Rabenseifner:                   2·(⌈s / w⌉ − 1)      (the two passes share a configuration at the turn)
        Bruck:                          two partners per step (send to i+2^d, receive from i−2^d)

    ``algorithm`` is the name of the function in this module. Raises
    ``ValueError`` when one step's partners do not fit in the ports. For Bruck
    in a group that is not a power of two, partners that are the same rank
    (``i + 2^d`` and ``i − 2^e`` when ``2^d + 2^e = G``) are counted once.

    The three hypercube algorithms are counted on ``⌈log₂ G⌉`` steps with a
    new partner each, which is their schedule for a power-of-two ``G``. For
    another ``G`` the count follows the closed forms' convention (§5) and is
    not the count of a schedule that has been constructed; Bruck's count
    holds for any ``G``.
    """
    _known_algorithm(algorithm)
    if _noop(G):
        return 0
    w = _slots(ports, circuits_per_partner)
    steps = _step_partners(algorithm, int(G))
    configs, wired = 0, frozenset()
    for i, need in enumerate(steps):
        if len(need) > w:
            raise ValueError(
                f"{algorithm} needs {len(need)} partners in one step; "
                f"ports={ports} with {circuits_per_partner} circuits each hold {w}"
            )
        if need <= wired:
            continue
        configs += 1                                       # rewire: cover the longest run of steps from here
        wired = frozenset()
        for later in steps[i:]:
            if len(wired | later) > w:
                break
            wired = wired | later
    return configs - 1 if preconfigured else configs


def rewired_cost(
    algorithm: str,
    M: float,
    G: int,
    alpha_s: float,
    bw_Bps: float,
    ports: int,
    t_reconf_s: float,
    circuits_per_partner: int = 1,
    preconfigured: bool = True,
    overlap: bool = False,
) -> float:
    """A logarithmic-step algorithm on circuits that are rewired between its
    steps — ``06_optical_circuit_switching.md`` §4.1, §4.3.

        t = t_alg(α_link, BW = k·b) + n_R · t_R                    (overlap=False)

    ``bw_Bps`` (= b) is the rate of **one circuit**; every step runs on ``k =
    circuits_per_partner`` circuits, so the existing closed form applies at
    ``k·b``, and ``n_R`` is ``reconfigurations_needed``. This form waits for
    each rewiring and is an upper bound.

    Fixed wiring is the case ``n_R = 0``: when ``⌊ports/k⌋`` holds every
    partner the algorithm uses and the first wiring is in place
    (``preconfigured=True``, the default), nothing is rewired and the result
    is the hypercube wiring of §2.2 (the same closed form at ``k·b``)
    whatever ``t_reconf_s`` is — §4.7. ``preconfigured=False`` always charges
    at least one ``t_R``.

    ``k`` is not chosen for you, and the default of 1 leaves spare ports
    dark: the wiring of §2.2 that uses the ports is ``k = ⌊ports/s⌋`` for
    ``s`` partners, and the fully stacked schedule is ``k = ports``.

    For a ``G`` that is not a power of two the three hypercube algorithms
    keep ``⌈log₂ G⌉`` steps, as their closed forms do (§5): the result is an
    estimate in that convention, neither a bound nor the cost of a schedule
    that has been constructed. ``bruck_a2a`` is an upper bound there.

    ``overlap=True`` instead rewires each group of ``k`` ports as soon as its
    partner is no longer needed, while the other ports keep working: a step
    starts when the previous one has finished **and** its partners' circuits
    are up, ``t_R`` after their ports were released. It needs the per-step
    payloads, which are exact for power-of-two ``G`` only (``ValueError``
    otherwise, unless nothing is rewired), and scalar arguments.

    ``circuits_per_partner`` is a count: pass ``preconfigured`` and
    ``overlap`` by name.
    """
    _known_algorithm(algorithm)
    if _noop(G):
        return 0.0
    _check_inputs(M, alpha_s, bw_Bps)
    _check_reconf(t_reconf_s)
    G = int(G)
    w = _slots(ports, circuits_per_partner)
    k = int(circuits_per_partner)
    n_R = reconfigurations_needed(algorithm, G, ports, k, preconfigured)
    base = _REWIRED[algorithm](M, G, alpha_s, k * bw_Bps)
    if n_R == 0:
        return base                      # fixed wiring, in either form and for any G
    if not overlap:
        return base + n_R * t_reconf_s
    if G & (G - 1):
        raise ValueError(f"overlap=True needs a power-of-two group size, got {G}")

    steps = _step_partners(algorithm, G)
    times = [alpha_s + m / (k * bw_Bps) for m in _step_payloads(algorithm, M, G)]

    def next_use(partner, start: int) -> int:
        for j in range(start, len(steps)):
            if partner in steps[j]:
                return j
        return len(steps)

    # Slots: partner -> (time its circuits are up, time it was last used).
    first = []
    for need in steps:
        for q in sorted(need, key=repr):
            if q not in first and len(first) < w:
                first.append(q)
    t0 = 0.0 if preconfigured else t_reconf_s
    ready = {q: t0 for q in first}
    freed = {q: t0 for q in first}
    now = 0.0
    for i, need in enumerate(steps):
        for q in sorted(need, key=repr):
            if q in ready:
                continue
            # Evict the wired partner needed furthest in the future (never one this step
            # needs); among those, the one whose ports have been idle longest.
            victim = max((v for v in ready if v not in need),
                         key=lambda v: (next_use(v, i), -freed[v], repr(v)))
            start = freed.pop(victim)
            ready.pop(victim)
            ready[q] = start + t_reconf_s
            freed[q] = ready[q]
        begin = max([now] + [ready[q] for q in need])
        now = begin + times[i]
        for q in need:
            freed[q] = now
    return now


def exchange_rounds(G: int, ports: int) -> int:
    """Configurations a rank with ``ports`` ports needs to hold a circuit to
    every one of its ``G − 1`` peers once — ``06_optical_circuit_switching.md``
    §4.4.

        ⌈(G−1) / ports⌉      even G or even ports (round-robin matchings, or rings in both directions)
        ⌈ G    / ports⌉      odd G and odd ports (one rank sits out of every matching)

    1 when ``ports ≥ G − 1`` (the wired mesh of §2.3).
    """
    if _noop(G):
        return 0
    ports = _positive_int(ports, "ports")
    G = int(G)
    if ports >= G - 1:
        return 1
    return -(-(G - 1) // ports) if (G % 2 == 0 or ports % 2 == 0) else -(-G // ports)


def _short_round_circuits(G: int, ports: int, n_c: int) -> int:
    """Circuits per pair in the one round of a rotating exchange that has
    fewer partners than ports (1 when it has none to spare)."""
    if n_c == 1:
        left = G - 1                                   # the mesh: every peer in one round
    elif G % 2 and ports % 2:
        left = G - (n_c - 1) * ports                   # near-perfect matchings: G of them
    else:
        left = G - 1 - (n_c - 1) * ports               # perfect matchings, or rings
    return ports // left


def rotating_exchange(
    M: float,
    G: int,
    alpha_s: float,
    bw_Bps: float,
    ports: int,
    t_reconf_s: float,
    passes: int = 1,
    preconfigured: bool = True,
) -> float:
    """Direct exchange with fewer ports than peers: rewire between rounds —
    ``06_optical_circuit_switching.md`` §4.4.

        t = passes · [ (n_c − 1)·( α_link + (M/G) / b )
                       + α_link + (M/G) / (c·b)  +  (n_c − 1)·t_R ]

    Each round a rank holds circuits to a set of peers and exchanges one
    ``M/G`` shard with each; the fabric is then rewired to the next set,
    ``n_c = exchange_rounds(G, ports)`` rounds in all, the fewest possible.
    ``n_c − 1`` rounds are full: ``ports`` peers, one circuit each. The
    remaining round holds the ``r`` peers left over, and its spare ports are
    stacked, ``c = ⌊ports / r⌋`` circuits per pair, with

        r = (G − 1) − (n_c − 1)·ports      even G or even ports, or a single round
        r =  G      − (n_c − 1)·ports      odd G and odd ports, n_c ≥ 2

    (in the odd case the rounds are made of matchings that each leave one
    rank out, so a rank has ``r − 1`` or ``r`` peers in the short round, and
    ``ports − 1`` or ``ports`` in a full one).

    ``passes=1`` is reduce-scatter, all-gather or all-to-all; ``passes=2`` is
    all-reduce (the all-gather pass visits the configurations in reverse, so
    the turn costs no rewiring). ``bw_Bps`` (= b) is the rate of one circuit.
    Once every peer fits (``n_c = 1``) the only round is the short one, ``r =
    G − 1``, and this equals the ``direct_exchange_*`` functions at
    ``⌊ports/(G−1)⌋·b``. The rounds are synchronized, so no port can be
    rewired ahead of its partner's and rewirings cannot be overlapped. The
    first configuration is taken as set before the exchange starts;
    ``preconfigured=False`` charges one more ``t_R`` for it.

    Plans with more than ``n_c`` rounds (more circuits per pair, paid for in
    rewirings) are not considered. The round count is that of a switch able
    to join any two ranks (see §4.4 for a two-sided switch with an odd port
    count).
    """
    if isinstance(passes, bool) or passes not in (1, 2):
        raise ValueError(f"passes must be 1 (RS, AG, A2A) or 2 (AR), got {passes!r}")
    if _noop(G):
        return 0.0
    _check_inputs(M, alpha_s, bw_Bps)
    _check_reconf(t_reconf_s)
    G = int(G)
    n_c = exchange_rounds(G, ports)
    c = _short_round_circuits(G, int(ports), n_c)
    full_round = alpha_s + (M / G) / bw_Bps
    if c == 1:
        total = passes * n_c * full_round
    else:
        short_round = alpha_s + (M / G) / (c * bw_Bps)
        total = passes * ((n_c - 1) * full_round + short_round) if n_c > 1 else passes * short_round
    n_R = passes * (n_c - 1) + (0 if preconfigured else 1)
    return total + n_R * t_reconf_s if n_R else total


def reconfiguration_break_even(
    t_static_s: float, t_rewired_at_zero_s: float, n_reconf: int
) -> float:
    """Largest reconfiguration time at which rewiring still wins —
    ``06_optical_circuit_switching.md`` §4.5.

        t_R* = ( t_static − t_rewired at t_R = 0 ) / n_R

    Returns ``math.inf`` when no rewiring is needed and the rewired schedule
    is no slower, and ``0.0`` when the rewired schedule is slower even with
    instant rewiring. Scalar arguments only.

    Valid for a cost that grows by ``n_R · t_R``: ``rewired_cost`` in its
    waiting form and ``rotating_exchange``. The overlapped form hides part of
    each rewiring, so its cost is not linear in ``t_R`` and its crossing lies
    above this value; find it by evaluating ``rewired_cost(overlap=True)``.
    """
    if not _whole(n_reconf) or n_reconf < 0:
        raise ValueError(f"n_reconf must be a non-negative integer, got {n_reconf!r}")
    if not (0 <= t_static_s < math.inf) or not (0 <= t_rewired_at_zero_s < math.inf):
        raise ValueError("times must be finite and non-negative")
    gain = t_static_s - t_rewired_at_zero_s
    if gain < 0:
        return 0.0
    if n_reconf == 0:
        return math.inf
    return gain / n_reconf


# ---------------------------------------------------------------------------
# Realistic-cost helpers
# ---------------------------------------------------------------------------


def realistic_cost(
    cost_fn,
    *args,
    eta_alpha: float = 1.0,
    eta_beta: float = 1.0,
    **kwargs,
) -> float:
    """Apply η contention coefficients to a single-tier primitive in this
    module — ``05_contention_and_congestion.md`` §4.

    Binds the call to ``cost_fn``'s signature, scales its ``alpha_s`` and
    ``bw_Bps`` arguments through ``apply_eta`` and calls it. Flags such as
    ``pipelined`` or ``wraparound`` may be passed positionally or by keyword.
    Functions without ``alpha_s`` / ``bw_Bps`` parameters (the hierarchical
    helpers, which take per-tier values) raise ``TypeError`` — pre-discount
    each tier with ``apply_eta`` instead (§4.2).

    Example:

        from core.collective_cost import ring_all_reduce, realistic_cost
        # NVLink+NVSwitch crossbar profile (η_α=1.0, η_β=0.80)
        t = realistic_cost(ring_all_reduce, M, G, alpha, bw,
                           eta_alpha=1.0, eta_beta=0.80)
    """
    bound = inspect.signature(cost_fn).bind(*args, **kwargs)
    if "alpha_s" not in bound.arguments or "bw_Bps" not in bound.arguments:
        raise TypeError(
            f"{getattr(cost_fn, '__name__', cost_fn)} has no alpha_s / bw_Bps "
            "arguments; apply apply_eta() per tier instead"
        )
    bound.arguments["alpha_s"], bound.arguments["bw_Bps"] = apply_eta(
        bound.arguments["alpha_s"], bound.arguments["bw_Bps"], eta_alpha, eta_beta
    )
    return cost_fn(*bound.args, **bound.kwargs)


# ---------------------------------------------------------------------------
# Sanity check against the canonical regression anchors
# ---------------------------------------------------------------------------


# (label, target μs) — ``04_in_network_collectives.md`` §3.1 (ideal) and
# ``05_contention_and_congestion.md`` §5.1 (realistic η, §4.1 profile).
# N=512, M=16 MB, α=0.5 μs, BW=900 GB/s. Targets are the exact values to two
# decimals; the docs print them rounded (546, 45, 18.8, 56.5, 35, 53, 84 μs).
ANCHOR_TOLERANCE_US = 0.005


def canonical_anchors() -> list[tuple[str, float, float]]:
    """Evaluate the canonical N=512 anchors; returns (label, value μs, target μs)."""
    M = 16e6
    G = 512
    alpha = 0.5e-6
    bw = 900e9
    dims = (8, 8, 8)

    def us(t: float) -> float:
        return t * 1e6

    return [
        ("ideal: star + ring AR",
         us(ring_all_reduce(M, G, alpha, bw)), 546.49),
        ("ideal: star + DBT (pipelined, single-port)",
         us(tree_all_reduce(M, G, alpha, bw, pipelined=True)), 44.56),
        ("ideal: hyp. 512-port star + NVLS",
         us(inc_all_reduce(M, alpha, bw)), 18.78),
        ("ideal: torus 8³ dim-decomp ring AR",
         us(torus_all_reduce(M, dims, alpha, bw)), 56.49),
        ("realistic: star + NVLS (η_β=0.52)",
         us(realistic_cost(inc_all_reduce, M, alpha, bw,
                           eta_alpha=1.00, eta_beta=0.52)), 35.19),
        ("realistic: star + DBT (η_β=0.80)",
         us(realistic_cost(tree_all_reduce, M, G, alpha, bw, pipelined=True,
                           eta_alpha=1.00, eta_beta=0.80)), 53.44),
        ("realistic: torus 8³ (η_α=1.20, η_β=0.60)",
         us(realistic_cost(torus_all_reduce, M, dims, alpha, bw,
                           eta_alpha=1.20, eta_beta=0.60)), 84.34),
    ]


def _self_test() -> None:
    """Reproduce the canonical N=512 anchors and fail loudly on drift."""
    print("N=512, M=16 MB, α=0.5 μs, BW=900 GB/s:")
    for label, value, target in canonical_anchors():
        print(f"  {label:45s} {value:7.2f} μs   (target {target:.2f})")
        assert abs(value - target) <= ANCHOR_TOLERANCE_US, (label, value, target)
    print("all anchors within tolerance")


if __name__ == "__main__":
    _self_test()
