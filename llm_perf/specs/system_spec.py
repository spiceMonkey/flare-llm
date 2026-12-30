
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union


@dataclass
class MemoryTierSpec:
    """One memory tier exposed by a device.

    Per `sram.md §1.1`, devices expose an ordered list
    of memory tiers, fastest first. Each tier carries a capacity, an effective
    peak read bandwidth, a first-byte latency, and a sustained-bandwidth
    deflator. The `eta_beta` deflator follows the same convention as
    collective contention (`collectives/05_contention_and_congestion.md`):
    1.0 = peak, < 1 = sustained-throughput losses (HBM refresh + bank
    conflicts ≈ 0.92, LPDDR5 ≈ 0.85, SRAM ≈ 1.0; sram.md §1.2).

    The `alpha_us` first-byte cost enters the device roofline as one
    transaction per tier per step (sram.md §2.1, full α–β form). For the
    on-die / co-packaged tiers in scope here it is structurally
    negligible (SRAM ~1 ns, HBM ~10 ns, LPDDR5 ~200 ns) and the JSON
    specs leave it at 0; it is kept on the spec so the formula stays in
    the standard α–β form and so small-read regimes (paged-attention
    block fetch, flash-style spill — sram.md §2.1) can reinstate it.
    """

    name: str                      # e.g. "hbm", "sram", "lpddr5"
    capacity_GB: float             # per-device capacity (GB, decimal)
    bandwidth_GBps: float          # peak read bandwidth (GB/s)
    alpha_us: float = 0.0          # first-byte latency (μs); 1 transaction / tier / step
    eta_beta: float = 1.0          # sustained-BW deflator ∈ (0, 1]; 1.0 = peak


@dataclass
class DeviceSpec:
    """Single device (GPU/NPU) specs.

    The legacy fields `hbm_capacity_GB` / `hbm_bandwidth_GBps` model the
    device's main DRAM-like tier and remain required for back-compat. Two
    additive paths to multi-tier:

      1. **Top-level `sram_capacity_MB` / `sram_bandwidth_TBps`** (PR3): a
         fast on-die SRAM cache layered on top of the main DRAM tier.
         Shipped naming convention for SRAM-augmented devices like d-Matrix
         Corsair (SRAM + LPDDR5 represented as SRAM + "hbm" slot). Units
         chosen to match natural magnitudes: MB and TB/s.

      2. **Explicit `tiers: List[MemoryTierSpec]`** (PR1): an ordered list
         for arbitrary multi-tier topologies. Use this when the field-name
         conventions of (1) don't fit (e.g., a 3+ tier device, or non-HBM
         main memory where you want an accurate `name` like "lpddr5").

    Downstream code should call `get_tiers()` instead of reading any of these
    fields directly. The shim materializes:

      - `tiers` if non-empty (path 2)
      - `[SRAM tier, HBM tier]` if `sram_*` is set (path 1, sram.md §1.1)
      - `[HBM tier]` otherwise (legacy single-tier; preserves regression)

    Auto-materialized tiers use `eta_beta = 1.0` to keep `t_mem` numerically
    identical to the legacy `T_step / BW_mem` formula. New devices wanting
    the sram.md §1.2 defaults (HBM=0.92, LPDDR5=0.85) should use path 2.
    """

    name: str
    hbm_capacity_GB: float        # capacity per device (GB, decimal)
    hbm_bandwidth_GBps: float      # effective memory bandwidth (GB/s)
    peak_flops_TF: float           # peak compute throughput (TFLOPs)
    sram_capacity_MB: Optional[float] = None   # optional fast SRAM tier (MB)
    sram_bandwidth_TBps: Optional[float] = None  # optional fast SRAM BW (TB/s)
    tiers: List["MemoryTierSpec"] = field(default_factory=list)

    # ── Static compute deflator (Phase F) ──────────────────────────────
    # Per-device "sustained / nameplate" compute factor, symmetric to
    # MemoryTierSpec.eta_beta on the memory side. Multiplies
    # peak_flops_TF at runtime in `effective_peak_flops_TF`. Captures
    # chip-wide architectural overhead (instruction issue, FP exception
    # handling, SM occupancy floor) that's independent of microbatch
    # size — distinct from the dynamic tensor_core_efficiency curve
    # below, which captures the mb-dependent tile-floor effect.
    # 1.0 = chip sustains nameplate FP16 dense peak (matches every
    # existing system JSON's pre-Phase-F behavior).
    peak_flops_eta: float = 1.0

    # ── Published per-precision compute peaks (optional) ───────────────
    # Maps bytes per parameter → dense peak TFLOPs for chips whose compute
    # does not follow the linear byte-ratio rule that `peak_flops_TF`
    # assumes (peak(p) = peak_FP16 · 2 / bytes). d-Matrix Corsair is the
    # case in the database: its vendor figures quadruple per halving of
    # precision (16-bit 75, 8-bit 300, 4-bit 1200 TFLOPs per chiplet).
    # When set, the table replaces the byte-ratio rule for this device
    # (`peak_flops_eta` still applies): an exact key is used as is, a
    # precision between two keys is interpolated geometrically, and one
    # outside the table is byte-ratio scaled from the nearest key.
    # None (default) = byte-ratio rule from `peak_flops_TF`.
    peak_flops_TF_by_precision: Optional[Dict[float, float]] = None

    # ── Static HBM BW deflator on legacy single-tier path (Phase F) ────
    # Convenience field: the chip-baseline "sustained / nameplate" HBM
    # BW factor, applied to the auto-materialized HBM tier when the
    # device uses the legacy single-tier convention (no explicit
    # `tiers` block). Lets a user encode the chip baseline in the
    # system JSON without converting to explicit tiers.
    # Multi-tier devices that ship explicit `tiers` blocks should set
    # eta_beta per tier directly (this field is ignored when `tiers` is
    # non-empty).
    # 1.0 = chip sustains nameplate HBM BW (legacy default).
    hbm_eta_beta: float = 1.0

    # ── Dynamic compute curve (Phase F; was on TuningSpec) ─────────────
    # Tensor Core efficiency η_TC(mb) — piecewise-linear curve mapping
    # microbatch size mb (= B / PP) to a derate factor in [0, 1] applied
    # multiplicatively on top of `peak_flops_eta`. Captures TC tile-floor
    # underutilization (FP8 wgmma needs M ≥ 64 for full peak; below that
    # the kernel is partially serialized).
    # When None, η_TC = 1.0 always (legacy behavior — no compute derate).
    # Convention: anchor η_TC(mb→large) = 1.0 so peak_flops_eta carries
    # the chip-wide ceiling and this curve only adds the small-mb derate.
    # Representative FP8 ramp on Hopper / Blackwell:
    #     {1: 0.05, 16: 0.4, 64: 0.8, 256: 1.0}
    tensor_core_efficiency: Optional[Dict[int, float]] = None

    # ── Dynamic memory BW curve (Phase F; was on TuningSpec) ───────────
    # B-dependent sustained HBM bandwidth η_β(B) — piecewise-linear curve
    # mapping active-sequence count B to a derate in (0, 1] applied
    # multiplicatively on top of per-tier `eta_beta`. Captures concurrent-
    # stream HBM controller saturation (paged-attention block-table
    # stress, MoE expert hopping, multiple KV streams).
    # When None, η_β(B) = 1.0 always (no B-dependent derate; per-tier
    # `eta_beta` continues to apply unchanged).
    # Convention: anchor η_β(B=1) = 1.0 so per-tier `eta_beta` carries
    # the single-stream sustained / nameplate ratio and this curve only
    # adds the contention-with-B derate.
    # Representative HBM3e ramp on Blackwell production stacks:
    #     {1: 0.92, 64: 0.85, 512: 0.75, 4096: 0.55}
    bw_efficiency: Optional[Dict[int, float]] = None

    def get_tiers(self) -> List["MemoryTierSpec"]:
        """Return the device's memory tier list, materializing a shim from
        the legacy / sram_* fields when `tiers` is empty.

        Materialization order (sram.md §1.1, fastest first):
          - explicit `tiers` (if non-empty)
          - `[SRAM tier, HBM tier]` if `sram_*` set (PR3 convention)
          - `[HBM tier]` (legacy single-tier path)
        """
        if self.tiers:
            return self.tiers
        materialized: List["MemoryTierSpec"] = []
        if self.sram_capacity_MB is not None and self.sram_bandwidth_TBps is not None:
            materialized.append(
                MemoryTierSpec(
                    name="sram",
                    capacity_GB=self.sram_capacity_MB / 1000.0,  # MB → GB (decimal)
                    bandwidth_GBps=self.sram_bandwidth_TBps * 1000.0,  # TB/s → GB/s
                    alpha_us=0.0,
                    eta_beta=1.0,
                )
            )
        materialized.append(
            MemoryTierSpec(
                name="hbm",
                capacity_GB=self.hbm_capacity_GB,
                bandwidth_GBps=self.hbm_bandwidth_GBps,
                alpha_us=0.0,
                eta_beta=self.hbm_eta_beta,
            )
        )
        return materialized


@dataclass
class CrossbarTier:
    """One crossbar switching tier (single monolithic chip abstraction).

    Default topology for all existing system JSONs. `ports` is the radix —
    the number of ranks reachable within this tier from any single rank.
    Cumulative reach at tier k is the product of ports over tiers 0..k.
    See collectives/02_topology_mapping.md §2 (star) / collectives/04_in_network_collectives.md (INC) for the cost forms consumed by each tier kind.

    Contention coefficients `eta_alpha` (≥ 1, inflates α) and `eta_beta`
    (∈ (0, 1], deflates BW) coarsen dynamic contention into the α–β model
    per collectives/05_contention_and_congestion.md. Defaults are 1.0 (ideal).

    `inc` flags in-network collective support on this tier's switch ASIC:
    "none" (software collectives only), "sharp_class" (NVLink SHARP / NVLS,
    Quantum SHARP, Spectrum-X SHARP — switch ALU + multicast crossbar;
    accelerates AR / AG / RS), or "hw_a2a" (Tomahawk Ultra / Rubin-class
    crossbar scatter-gather; accelerates AR / AG / RS *and* A2A). The
    legacy values "nvls" and "sharp" are accepted by the loader and mapped
    to "sharp_class" for backwards compatibility. When set, `inc_alpha_us`
    optionally overrides the switch-cut-through α used on the INC path —
    0.0 means "reuse alpha_us" (i.e., model assumes the tier's α already
    captures cut-through latency).

    `schedule_island_ports` (default 0 = off) lets software on this
    single-tier fabric also group its ranks into islands of that many ports
    and run the hierarchical schedule (reduce-scatter in each island, a
    sub-all-reduce across islands, all-gather in each island) that a
    multi-tier chain of the same geometry is given; the dispatcher then
    uses the cheaper of the flat and the grouped schedule. A switch that
    reaches every rank in one hop can run any grouping, so this is a
    schedule choice, not a hardware property. Set it on an idealized flat
    reference fabric that is compared against a tiered one (to the tiered
    fabric's inner radix): without it the flat fabric is only offered one
    ring or tree over the whole group and can price above the fabric it is
    meant to bound. Use the tiered fabric's inner radix and nothing
    smaller: a smaller island would also regroup collectives that fit
    inside one island of the tiered fabric, and the two fabrics would then
    differ for reasons other than the tier boundary. Left at 0 on real
    systems, where a pinned algorithm keeps its literal single-level
    meaning.

    See collectives/04_in_network_collectives.md and
    collectives/04_in_network_collectives.md.
    """

    name: str
    ports: int                     # radix at this tier (reachable ranks)
    bw_per_port_GBps: float        # effective per-port bandwidth (GB/s)
    alpha_us: float                # per-traversal latency (microseconds)
    topology: str = "crossbar"
    eta_alpha: float = 1.0         # contention α-inflator (≥ 1; ideal = 1)
    eta_beta: float = 1.0          # contention BW-deflator (∈ (0, 1]; ideal = 1)
    inc: str = "none"              # "none" | "sharp_class" | "hw_a2a"
    inc_alpha_us: float = 0.0      # switch-cut-through α on INC path; 0 = reuse alpha_us
    oversubscription: float = 1.0  # tier oversubscription ratio s ≥ 1; caps eta_beta at 1/s
    schedule_island_ports: int = 0  # 0 = off; else island size for grouped (hierarchical) schedules


@dataclass
class TorusTier:
    """One k-D torus tier.

    `dims` is (D_1, ..., D_k); reach is prod(dims). Each node has 2k neighbor
    links; `bw_per_port_GBps` is the per-link single-direction bandwidth.
    Diameter = sum(floor(D_i/2)); bisection cut binds the largest dim.
    See collectives/02_topology_mapping.md §3 for the dim-decomposed primitive cost forms.

    Contention coefficients `eta_alpha`, `eta_beta` as in `CrossbarTier`;
    see collectives/05_contention_and_congestion.md.
    """

    name: str
    dims: Tuple[int, ...]          # (D_1, ..., D_k)
    bw_per_port_GBps: float        # per-link single-direction BW (GB/s)
    alpha_us: float                # per-hop latency (μs)
    topology: str = "torus"
    eta_alpha: float = 1.0         # contention α-inflator
    eta_beta: float = 1.0          # contention BW-deflator

    @property
    def ports(self) -> int:
        """Reach = prod(dims). Exposed for compatibility with span_tiers."""
        n = 1
        for d in self.dims:
            n *= d
        return n


@dataclass
class MeshTier:
    """One mesh tier — handles both full mesh and k-D mesh via the `full` flag.

    `full=True`: full mesh — every node connects directly to every other node
    (single hop, full bisection). $\\binom{N}{2}$ edges. Examples: chiplet UCIe
    interposer, DGX-1/DGX-2 hybrid cube-mesh (legacy). Cost formulas match a
    single-tier crossbar exactly (single hop, full bisection); the dispatcher
    routes a full-mesh tier through the crossbar primitives. `dims` is
    expected to be a 1-tuple `(N,)` here.

    `full=False`: k-D mesh — torus without wraparound edges. Open-line bucket
    brigade along each axis. AR/AG/RS cost formulas match torus exactly
    (open-line still telescopes BW-optimally); A2A pays a 2× BW penalty
    versus torus because the bisection cut is halved (missing wraparound
    edges) — $D_\\mathrm{max}/4$ instead of $D_\\mathrm{max}/8$. The
    dispatcher routes a k-D-mesh tier through the torus primitives with
    `wraparound=False`.

    No `inc` field — mesh has no switch ASIC; INC is structurally absent.

    See collectives/02_topology_mapping.md §4 (mesh) and the
    explainer `02_topology_mapping.md §4` for full vs k-D mesh derivations.
    """

    name: str
    dims: Tuple[int, ...]          # full=True: (N,); full=False: per-axis extents
    bw_per_port_GBps: float        # per-link single-direction BW (GB/s)
    alpha_us: float                # per-link / per-hop latency (μs)
    full: bool = False             # True for full mesh, False for k-D mesh
    topology: str = "mesh"
    eta_alpha: float = 1.0         # contention α-inflator
    eta_beta: float = 1.0          # contention BW-deflator

    @property
    def ports(self) -> int:
        """Reach = prod(dims). For full mesh dims=(N,) so ports=N; for k-D mesh
        ports = ∏ dim_i = N (total node count). Exposed for compatibility with
        span_tiers and the dispatcher's tier walk."""
        n = 1
        for d in self.dims:
            n *= d
        return n


CIRCUIT_WIRINGS = ("mesh", "ring")


@dataclass
class CircuitTier:
    """An outer tier of held optical circuits between blocks of devices, in
    place of a packet spine (collectives/06_optical_circuit_switching.md §2.5).

    A block is everything the inner tiers of the chain reach (a rack, a box);
    its devices sit behind the block's own packet switch and share the
    block's `uplinks_per_block` uplinks. The circuits are static: they are
    wired before the job and never changed, so there is no reconfiguration
    time here and none is assumed. With no inner tier a block is one device
    and `uplinks_per_block` is its own port count.

    `ports` is the number of blocks wired together (so reach and
    `system_resize` work as for a packet tier). The wiring covers all of
    them: a group that spans fewer blocks drives only its share of the
    circuits. To price a fabric that is cut per job, size the system to the
    job.

    `wiring`:
      "mesh" - every block pair holds floor(uplinks / (ports - 1)) circuits;
               collectives use the direct exchange between blocks.
      "ring" - each block holds floor(uplinks / 2) circuits to each of two
               neighbours; all-reduce and all-gather run both ways round,
               all-to-all traffic is relayed by the blocks in between.
    Uplinks left over by the integer division stay dark.

    `bw_per_port_GBps` keeps its meaning of every tier: what one device can
    inject into the tier, one direction (its NIC). `uplink_GBps` is the rate
    of one uplink; None means the same rate. `alpha_us` is the start-up of a
    path through the two blocks' own switches, with no spine traversal.

    A circuit carries no reduction or multicast, so the tier has no `inc`
    field. `eta_beta` < 1 lowers the circuits and the NIC together. It can
    stand for traffic a mesh does not match (a hottest block pair with
    (1 + s) times the average load is eta_beta = 1 / (1 + s)) as long as the
    circuits, not the NICs, set the rate.
    """

    name: str
    ports: int                     # blocks wired together
    uplinks_per_block: int         # circuits one block can hold
    bw_per_port_GBps: float        # per-device injection rate, one direction (GB/s)
    alpha_us: float                # start-up of a block-to-block path (microseconds)
    wiring: str = "mesh"           # "mesh" | "ring"
    uplink_GBps: Optional[float] = None  # rate of one uplink, one direction; None = bw_per_port_GBps
    topology: str = "circuit"
    eta_alpha: float = 1.0         # contention α-inflator
    eta_beta: float = 1.0          # BW-deflator on circuits and NIC

    def __post_init__(self) -> None:
        if self.wiring not in CIRCUIT_WIRINGS:
            raise ValueError(f"CircuitTier {self.name!r}: wiring must be one of {CIRCUIT_WIRINGS}, got {self.wiring!r}")
        for field_name in ("ports", "uplinks_per_block"):
            val = getattr(self, field_name)
            if isinstance(val, bool) or int(val) != val or val < 1:
                raise ValueError(f"CircuitTier {self.name!r}: {field_name} must be a positive integer, got {val!r}")
        if not self.bw_per_port_GBps > 0.0:
            raise ValueError(f"CircuitTier {self.name!r}: bw_per_port_GBps must be > 0, got {self.bw_per_port_GBps!r}")
        if self.uplink_GBps is not None and not self.uplink_GBps > 0.0:
            raise ValueError(f"CircuitTier {self.name!r}: uplink_GBps must be > 0 or None, got {self.uplink_GBps!r}")


# Discriminated-union type alias for static checkers. At runtime, use
# `tier.topology` (and for mesh, `tier.full`) to branch.
TierSpec = Union[CrossbarTier, TorusTier, MeshTier, CircuitTier]


@dataclass
class FabricSpec:
    """One physical network technology, described as an ordered tier list.

    A fabric represents a single underlying network (e.g. NVLink5, InfiniBand,
    Ethernet). Collectives map onto an ordered chain of fabrics in
    `SystemSpec.collective_fabrics`; tiers from every fabric in the chain are
    walked innermost-first to cost a collective via `span_tiers`.
    """

    name: str
    tiers: List[TierSpec] = field(default_factory=list)


def span_tiers(
    tiers: List[TierSpec], group_size: int
) -> Tuple[float, float, int]:
    """Return (alpha_total_us, bw_min_GBps, n_tiers_crossed) for a collective
    over `group_size` ranks walking `tiers` innermost-first.

    Accumulates α across every tier touched and floors bandwidth to the
    narrowest tier actually crossed. Returns (0, 0, 0) for trivial collectives.
    If `group_size` exceeds total reach, returns the outermost configuration.

    Crossbar-only helper: the α-sum / BW-min flatten pattern is exact for
    crossbar tiers but approximate for torus. Topology-aware dispatch lives
    in `core/primitives/dispatch.py`.
    """
    if group_size <= 1 or not tiers:
        return 0.0, 0.0, 0

    alpha_total = 0.0
    bw_min = float("inf")
    reach = 1
    crossed = 0
    for tier in tiers:
        reach *= max(1, tier.ports)
        alpha_total += tier.alpha_us
        bw_min = min(bw_min, tier.bw_per_port_GBps)
        crossed += 1
        if reach >= group_size:
            return alpha_total, bw_min, crossed

    return alpha_total, bw_min, crossed


COLLECTIVES: Tuple[str, ...] = ("TP", "EP", "SP", "PP")


PATH_STAGE_SCOPES = ("host", "gpu", "path", "tier")


@dataclass
class PathStageSpec:
    """One stage of a path that a KV cache takes between memory and the GPUs.

    Same format as a network fabric tier (`ports` in parallel, a rate per
    port, a latency), so a root complex, a PCIe link, a CXL device or a CXL
    switch is each one entry and a path is an ordered list of them. The
    stage latencies add and the bytes move at the slowest stage
    (`core.kv_transfer.transfer_time`).

    `per` says what `ports` counts:
      "host" - per host; the stage is CPU-side (a root complex, the copy
               through pinned memory) and takes `HostSpec.eta_busy`;
      "gpu"  - per GPU that receives the transfer (a PCIe link into a GPU);
      "path" - as written (the links between two pools, the CXL devices or
               drives behind one path);
      "tier" - per host, for the memory or storage tier at the far end of a
               host path (its capacity is per host, so its rate is too). Not
               CPU-side: it does not take `HostSpec.eta_busy`.
    """

    name: str
    bw_per_port_GBps: float        # rate per port (GB/s, decimal)
    ports: int = 1
    per: str = "path"              # "host" | "gpu" | "path" | "tier"
    alpha_us: float = 0.0          # latency the stage adds per transfer (microseconds)

    def __post_init__(self) -> None:
        if self.per not in PATH_STAGE_SCOPES:
            raise ValueError(f"PathStageSpec.per must be one of {PATH_STAGE_SCOPES}, got {self.per!r}")
        if not self.bw_per_port_GBps > 0.0:
            raise ValueError(f"PathStageSpec {self.name!r}: bw_per_port_GBps must be > 0, got {self.bw_per_port_GBps!r}")
        if int(self.ports) != self.ports or self.ports < 1:
            raise ValueError(f"PathStageSpec {self.name!r}: ports must be a positive integer, got {self.ports!r}")
        if self.alpha_us < 0.0:
            raise ValueError(f"PathStageSpec {self.name!r}: alpha_us must be >= 0, got {self.alpha_us!r}")


@dataclass
class KVTierSpec:
    """One off-GPU tier of a host that can hold KV caches (warm memory).

    Not a device memory tier (`MemoryTierSpec`): the decode step never reads
    it. It is read only when a cache moves, and it reaches the GPUs over a
    path of the host (`HostSpec.paths`), which `path` names.

    Host DRAM and CXL memory are described this way today. A flash tier is
    the same entry with a write rate below its read rate; a remote store is
    the same entry whose path contains a network stage.
    """

    name: str
    capacity_GB: float                     # per host (GB, decimal)
    read_GBps: float                       # rate per port when a cache is fetched from the tier
    write_GBps: Optional[float] = None     # rate per port when a cache is stored; None = read rate
    ports: int = 1                         # parallel devices behind the tier (CXL devices, drives)
    alpha_us: float = 0.0                  # first-byte latency per transfer (microseconds)
    path: str = ""                         # name of the HostSpec path from the tier into the GPUs

    def __post_init__(self) -> None:
        if self.capacity_GB < 0.0:
            raise ValueError(f"KVTierSpec {self.name!r}: capacity_GB must be >= 0, got {self.capacity_GB!r}")
        if not self.read_GBps > 0.0:
            raise ValueError(f"KVTierSpec {self.name!r}: read_GBps must be > 0, got {self.read_GBps!r}")
        if self.write_GBps is not None and not self.write_GBps > 0.0:
            raise ValueError(f"KVTierSpec {self.name!r}: write_GBps must be > 0 or None, got {self.write_GBps!r}")
        if int(self.ports) != self.ports or self.ports < 1:
            raise ValueError(f"KVTierSpec {self.name!r}: ports must be a positive integer, got {self.ports!r}")
        if self.alpha_us < 0.0:
            raise ValueError(f"KVTierSpec {self.name!r}: alpha_us must be >= 0, got {self.alpha_us!r}")


@dataclass
class HostSpec:
    """The host side of a system: how many GPUs share a host, and the paths
    a KV cache takes between the host and its GPUs.

    Optional on `SystemSpec`. The decode and prefill calculators never read
    it; only the end-to-end layer does. Without it no host limit is applied
    to any transfer.

    `paths` maps a name to an ordered chain of stages, from the memory side
    to the GPU. The rate of a CPU-side stage (`per="host"`) is a measured,
    per-platform number, not a derate of the PCIe lane rate: on a current
    8-GPU server the lanes add up to several hundred GB/s while the measured
    rate into the GPUs through the root complex is tens of GB/s.

    Calibration terms, all neutral by default:
      eta_busy      extra loss on the CPU-side stages while the host is busy
                    serving, in (0, 1];
      tau_block_us  CPU cost per cache block moved, charged
                    ceil(bytes / block_MB) times when both are set;
      pipelined     True: the stages stream, the slowest sets the rate;
                    False: each stage stores the whole cache before the next
                    starts, so the stage times add.
    """

    devices_per_host: int
    paths: Dict[str, List[PathStageSpec]] = field(default_factory=dict)
    # The path a staged prefill->decode handoff takes from host memory into
    # the GPUs (`DisaggSpec.staged`). Must name an entry of `paths` when set.
    handoff_path: str = ""
    eta_busy: float = 1.0
    tau_block_us: float = 0.0
    block_MB: float = 0.0
    pipelined: bool = True
    # Off-GPU tiers that can hold KV caches (warm memory), fastest first.
    # Empty = the host has no warm memory. Each tier names its path.
    tiers: List[KVTierSpec] = field(default_factory=list)

    def __post_init__(self) -> None:
        if int(self.devices_per_host) != self.devices_per_host or self.devices_per_host < 1:
            raise ValueError(f"HostSpec.devices_per_host must be a positive integer, got {self.devices_per_host!r}")
        if not 0.0 < self.eta_busy <= 1.0:
            raise ValueError(f"HostSpec.eta_busy must be in (0, 1], got {self.eta_busy!r}")
        if self.tau_block_us < 0.0 or self.block_MB < 0.0:
            raise ValueError(f"HostSpec.tau_block_us and block_MB must be >= 0, got {self.tau_block_us!r}, {self.block_MB!r}")
        for name, stages in self.paths.items():
            if not stages:
                raise ValueError(f"HostSpec.paths[{name!r}] is empty; a path needs at least one stage")
        if self.handoff_path and self.handoff_path not in self.paths:
            raise ValueError(f"HostSpec.handoff_path {self.handoff_path!r} is not in paths {sorted(self.paths)}")
        names = [t.name for t in self.tiers]
        if len(set(names)) != len(names):
            raise ValueError(f"HostSpec.tiers has duplicate names: {names}")
        for t in self.tiers:
            if t.path and t.path not in self.paths:
                raise ValueError(f"KVTierSpec {t.name!r} names path {t.path!r}, which is not in paths {sorted(self.paths)}")

    def get_tier(self, name: str) -> KVTierSpec:
        for t in self.tiers:
            if t.name == name:
                return t
        raise ValueError(f"unknown warm tier {name!r}; known: {[t.name for t in self.tiers]}")

    def get_path(self, name: str) -> List[PathStageSpec]:
        if name not in self.paths:
            raise ValueError(f"unknown host path {name!r}; known: {sorted(self.paths)}")
        return self.paths[name]

    def hosts_for(self, n_devices: int) -> float:
        """A replica's share of hosts: `n_devices / devices_per_host`.

        A replica of whole hosts gets them (8 GPUs on 8-GPU hosts: 1.0). A
        replica smaller than a host shares that host's memory, storage and
        root complex with the other replicas on it and is given its
        proportional share (4 GPUs: 0.5); so is a replica that does not fill
        its last host (12 GPUs: 1.5).
        """
        return max(1, n_devices) / self.devices_per_host


@dataclass
class SystemSpec:
    """System / cluster description.

    Networks are declared once as named fabrics; each collective (TP/EP/SP/PP)
    maps to an ordered list of fabric names it escalates through. Collectives
    spanning more ranks than a fabric's innermost tier can reach continue into
    the next fabric in the chain — this lets scale-up (NVLink) and scale-out
    (IB/Ethernet) be modeled as distinct physical networks.
    """

    name: str
    device: DeviceSpec
    num_devices: int
    fabrics: Dict[str, FabricSpec]
    collective_fabrics: Dict[str, List[str]]
    # Host side of the system (GPUs per host, paths between host and GPUs).
    # None = not described: no host limit on any transfer, no warm memory.
    host: Optional[HostSpec] = None

    def get_fabric_chain(self, collective: str) -> List[FabricSpec]:
        """Return the ordered FabricSpec list for a collective (TP/EP/SP/PP)."""
        chain_names = self.collective_fabrics[collective]
        return [self.fabrics[name] for name in chain_names]

    def get_tier_chain(self, collective: str) -> List[TierSpec]:
        """Return the concatenated tier list across the collective's fabric chain."""
        chain: List[TierSpec] = []
        for fabric in self.get_fabric_chain(collective):
            chain.extend(fabric.tiers)
        return chain
