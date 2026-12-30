"""Nested-partition layout: which fabric tier holds which parallelism axis.

The nested-partitioning rule used across the framework — and standard in
production deployments — is

    DP (outermost / slowest) → PP → EP → TP → SP (innermost / fastest)

with collective-heavy axes (TP, EP, SP) pinned to the innermost (highest-
bandwidth) fabric tier and bandwidth-tolerant axes (PP, DP) spilling to
outer tiers as needed. ``assign_tier_per_axis`` resolves a `PartitionSpec`
+ `SystemSpec` into a per-axis tier index under this rule.

The output is consumed by the comm-cost path so that, e.g., PP send/recv
between two adjacent stages is priced at the *correct* tier — the
framework would otherwise price every PP hop at tier 0 because
`cost_collective` is called with `G=2` (single hop), which always
resolves to the innermost tier even when PP physically spans an outer
fabric tier (e.g., d-Matrix squadrack PP=32 with TP=8 spanning the
ethernet rack-tier, not just the package D2D mesh).

Under TP+EP co-location (`FrameworkSpec.tp_ep_layout == "co_located"`), TP and EP
are overlaid on the same physical GPU set, so the cumulative-reach
calculation must count them once (as `max(TP, EP)`) rather than as their
product. The helper `_axis_size_for_reach` encodes this.
"""

import functools
import math
from typing import Dict, List, NamedTuple, Optional, Tuple

from ...specs.framework_spec import FrameworkSpec
from ...specs.partition_spec import PartitionSpec
from ...specs.system_spec import SystemSpec, TierSpec


# Inner-to-outer order used by the nested-layout rule.
DEFAULT_ORDER: Tuple[str, ...] = ("SP", "TP", "EP", "PP")


def _axis_size_for_reach(partition: PartitionSpec, framework: FrameworkSpec, axis: str) -> int:
    """Effective per-axis multiplier for cumulative-reach accumulation.

    Returns the raw ``getattr(partition, axis)`` for orthogonal layouts
    (the canonical product `SP*TP*EP*PP`). Under co-located layouts, TP and
    EP overlay on the same physical GPUs, so:

      - axis "TP" returns ``max(TP, EP)`` (the merged axis size)
      - axis "EP" returns 1 (already counted by the merged TP-axis above)

    Inert for non-overlapping axes (PP, SP) and orthogonal layouts.
    """
    if axis not in ("TP", "EP"):
        return max(1, getattr(partition, axis, 1))
    if framework.tp_ep_layout != "co_located":
        return max(1, getattr(partition, axis, 1))
    # Co-located: TP and EP share physical GPUs.
    if axis == "TP":
        return max(partition.TP, max(1, partition.EP))
    return 1  # axis == "EP" — absorbed into the merged TP axis above


def axis_stride(partition: PartitionSpec, framework: FrameworkSpec, axis: str) -> int:
    """Device slots each rank of `axis`'s collective group occupies.

    Under the nested layout an axis's group is built out of whole blocks of
    the axes inside it: a tensor-parallel rank is one sequence-parallel
    group, an expert-parallel rank is one TP×SP block, a pipeline stage is
    one EP×TP×SP block. The stride is the size of that block, so a group of
    `G` ranks physically spans `G · stride` devices. `cost_collective` uses
    it to decide which fabric tiers the collective crosses and how many of
    the group's ranks share an inner island.

    Co-located layouts overlay EP on the TP device set, so the EP stride is
    the TP stride (`SP`), not `SP · TP`.
    """
    SP = max(1, partition.SP)
    TP = max(1, partition.TP)
    EP = max(1, partition.EP)
    co_located = framework.tp_ep_layout == "co_located"
    if axis == "SP":
        return 1
    if axis == "TP":
        return SP
    if axis == "EP":
        return SP if co_located else SP * TP
    if axis == "PP":
        return SP * max(TP, EP) if co_located else SP * TP * EP
    raise ValueError(f"Unknown axis: {axis!r}")


def assign_tier_per_axis(
    partition: PartitionSpec,
    framework: FrameworkSpec,
    system: SystemSpec,
    role: str = "TP",
    order: Tuple[str, ...] = DEFAULT_ORDER,
) -> Dict[str, int]:
    """Map each parallelism axis to a fabric-tier index under nested layout.

    Walks ``order`` from innermost to outermost. For each axis, the
    cumulative product of inner-axis sizes is multiplied by this axis's
    size; the resulting "group reach" is matched against the cumulative
    reach of the fabric tiers (``prod(tier.ports)``), and the smallest
    tier whose reach covers the group is assigned.

    Trivial axes (size <= 1) get ``tier_index = 0`` (no comm; no cost).
    Groups that exceed the fabric's outermost reach also clamp to the
    outermost tier (the cost will be the worst case for that fabric).

    Co-located layouts merge TP and EP via ``_axis_size_for_reach`` so the
    cumulative product matches the actual replica size
    ``PP * max(TP, EP) * SP`` rather than the orthogonal `PP*TP*EP*SP`.

    Returns ``{axis_name: tier_index}`` for every axis in ``order``.
    The dict ordering matches ``order`` so callers can iterate predictably.
    """
    chain = system.get_tier_chain(role)
    if not chain:
        return {ax: 0 for ax in order}

    cumulative_reach = []
    reach = 1
    for tier in chain:
        reach *= max(1, tier.ports)
        cumulative_reach.append(reach)
    last_tier = len(chain) - 1

    assignment: Dict[str, int] = {}
    cumulative_group = 1
    for ax in order:
        # Raw axis size still drives the "is this axis trivial?" check —
        # if the user set EP=1, the EP collective never fires (orthogonal
        # or co-located). The cumulative-reach multiplier is tp_ep_layout-
        # aware via _axis_size_for_reach.
        raw_n = max(1, getattr(partition, ax, 1))
        if raw_n <= 1:
            assignment[ax] = 0
            continue
        cumulative_group *= _axis_size_for_reach(partition, framework, ax)
        assigned = last_tier  # default: outermost
        for i, r in enumerate(cumulative_reach):
            if r >= cumulative_group:
                assigned = i
                break
        assignment[ax] = assigned
    return assignment


def replicas_in_system(
    system: SystemSpec,
    replica_size: int,
    stages: int = 1,
    role: str = "PP",
) -> int:
    """How many whole replicas the system holds, respecting fabric islands.

    A replica is `stages` pipeline stages, each a block of
    `replica_size // stages` devices (the TP x EP x SP group). The block is
    the unit whose collectives are priced on the inner fabric tier, so it is
    the unit that must sit whole inside an island; consecutive stages may be
    in different islands, and their hop is priced on the tier that joins
    them. Blocks therefore tile islands, and a replica needs `stages` of
    them:

        blocks   = islands x floor(island / block)  (+ whatever fits in a partial island)
        replicas = blocks // stages

    Eight 72-GPU racks hold eight 64-GPU blocks: eight single-stage
    replicas, four two-stage ones, or two three-stage ones — not the nine,
    four and three that dividing 576 by the replica size gives. Devices left
    over inside an island idle.

    On a single-island fabric this is `num_devices // replica_size`. A block
    larger than the outermost island reach also falls back to the flat
    count; its collectives are already priced on the outer tiers. The
    calculators use `place_replicas`, which also places blocks larger than an
    inner island.
    """
    N = system.num_devices
    stages = max(1, int(stages))
    if replica_size <= 0:
        return 0
    block = max(1, replica_size // stages)
    chain = system.get_tier_chain(role)
    reach = 1
    for tier in chain:
        reach *= max(1, tier.ports)
        if reach >= block:
            if reach >= N:
                return N // replica_size
            n_islands, leftover = divmod(N, reach)
            blocks = n_islands * (reach // block) + leftover // block
            return blocks // stages
    return N // replica_size


# Where the replicas' expert groups sit: for each group of replicas that see the
# same thing, its share of all replicas and the splits of a replica's stages.
# A split is the number of the expert group's ranks in each island it touches.
Splits = Tuple[Tuple[float, Tuple[Tuple[int, ...], ...]], ...]


class Placement(NamedTuple):
    """How a system's replicas sit on its fabric islands (`place_replicas`)."""
    replicas: int
    splits: Optional[Splits] = None   # None: every group is spread evenly, the default price


def place_replicas(system: SystemSpec, partition: PartitionSpec, framework: FrameworkSpec, role: str = "PP") -> Placement:
    """Replicas the system holds, and how their expert groups split over islands.

    The count and the price of a replica belong to one placement:

    - A stage block that fits an inner island (a rack, a box) sits whole inside
      one: `replicas_in_system`.
    - A larger block is an expert group over several islands. Its units, the
      TP x SP groups, are priced on the inner tier, so each sits whole inside
      an island. The block is spread evenly over the fewest islands, the
      default price, when that holds as many replicas as packing them one
      after another. Otherwise the blocks are packed, which leaves uneven
      splits (72 + 8, 64 + 16, ... for blocks of 80 on racks of 72), and
      `splits` tells `cost_collective` which.
    - A TP or SP group that itself crosses islands runs the hierarchical
      schedule, which needs the same number of ranks in every island: the
      count is the one of the even spread.

    A replica that is no larger than the system counts at least once.
    """
    SP, TP, EP = max(1, partition.SP), max(1, partition.TP), max(1, partition.EP)
    if framework.tp_ep_layout == "co_located":
        # TP and EP share devices: EP / TP attention groups in one expert group.
        ranks_per_unit, units = TP, max(1, EP // TP)
    else:
        ranks_per_unit, units = 1, EP
    stages = max(1, partition.PP)
    ports = tuple(max(1, t.ports) for t in system.get_tier_chain(role))
    packed = _place(ports, system.num_devices, SP, TP, units, stages)
    if packed is None:
        return Placement(replicas_in_system(system, SP * TP * units * stages, stages, role))
    replicas, splits = packed
    if ports != tuple(max(1, t.ports) for t in system.get_tier_chain("EP")):
        splits = None                                  # the all-to-all runs on another fabric
    if splits is not None and ranks_per_unit > 1:
        splits = tuple((w, tuple(tuple(n * ranks_per_unit for n in s) for s in stage)) for w, stage in splits)
    return Placement(replicas, splits)


@functools.lru_cache(maxsize=65536)
def _place(ports: Tuple[int, ...], N: int, SP: int, TP: int, units: int, stages: int) -> Optional[Tuple[int, Optional[Splits]]]:
    """`place_replicas` for blocks larger than an inner island; None for the others."""
    unit = SP * TP
    block = unit * units
    if not ports or block <= ports[0]:
        return None
    inner, reach = ports[0], ports[0]
    for p in ports[1:]:
        reach *= p
        if reach >= block:
            break
    else:
        return None                                    # larger than the fabric: the flat count
    # The groups of islands a block has to stay inside, in devices.
    pools = [reach] * (N // reach) + ([N % reach] if N % reach else [])

    if unit <= inner:
        whole, ranks = unit, units                     # the expert group crosses
    elif SP <= inner:
        whole, ranks = SP, TP                          # the TP group crosses
    else:
        whole, ranks = 1, SP
    room = inner // whole                              # ranks an island has room for
    islands = -(-ranks // room)                        # the fewest islands that hold the group
    share = -(-ranks // islands)
    groups_per_block = block // (whole * ranks)
    even = sum(
        min((math.ceil(D / inner) * (room // share)) // islands // groups_per_block, D // block) for D in pools
    ) // stages
    if unit > inner:
        return max(1, even), None

    blocks: List[Tuple[int, ...]] = []
    for D in pools:
        free = [room] * (D // inner) + ([D % inner // whole] if D % inner >= whole else [])
        i = 0
        for _ in range(sum(free) // units):
            need, split = units, []
            while need:
                take = min(need, free[i])
                split.append(take); need -= take; free[i] -= take
                i += free[i] == 0
            blocks.append(tuple(split))
    packed = len(blocks) // stages
    if packed <= even:
        return max(1, even), None
    seen: Dict[Tuple[Tuple[int, ...], ...], int] = {}
    for r in range(packed):
        key = tuple(sorted(set(blocks[r * stages:(r + 1) * stages])))
        seen[key] = seen.get(key, 0) + 1
    return packed, tuple((n / packed, key) for key, n in seen.items())


def tier_at(system: SystemSpec, role: str, tier_index: int) -> TierSpec:
    """Return the tier at ``tier_index`` of the role's fabric chain.

    Out-of-range indices clamp to the outermost tier rather than raising,
    matching the behavior of ``assign_tier_per_axis``.
    """
    chain = system.get_tier_chain(role)
    if not chain:
        raise ValueError(f"No tier chain configured for collective role {role!r}")
    return chain[max(0, min(tier_index, len(chain) - 1))]
