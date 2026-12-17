"""FrameworkSpec — SW-stack-specific runtime behavior.

Captures the host-side overhead model, execution-mode choices, and
collective-dispatch knobs that depend on the production serving stack
rather than the workload, model, or hardware. Five orthogonal spec
axes:

    ModelSpec    = architecture (LlmModelSpec, MoESpec, MLASpec)
    SystemSpec   = hardware (DeviceSpec, FabricSpec, MemoryTierSpec)
    PartitionSpec = sharding (PP, TP, EP, SP)
    TuningSpec   = workload (S, B, chunk_size, placement, speculation,
                   chip-side derate curves: tensor_core_efficiency,
                   bw_efficiency)
    FrameworkSpec = stack runtime (host overhead, kernel launch budget,
                   collective algorithms + counts + overlap, MLA mode,
                   MoE A2A pattern, INC opt-in)

Any (model, system, partition, tuner, framework) tuple is a runnable
deployment configuration. Pre-canned framework JSONs live in
`database/framework/` and correspond 1:1 to the production stack
identifiers in InferenceX measurement metadata. See
`decode.md §7.1, §7.2` (host overhead),
`§5` (collective algorithms), `§6` (overlap composition).
"""

import math
from dataclasses import dataclass, field
from typing import Dict, Optional


@dataclass
class FrameworkSpec:
    """SW-stack-specific runtime behavior model.

    Sourced from `decode.md §7.1, §7.2` (host overhead) and
    `attention.md §3.5` (MLA execution mode). Per-stack typical values
    live in the `database/framework/` JSONs.
    """

    name: str

    # ── Host-side overhead model (decode.md §7.1, §7.3) ────────────────
    # Per-step host work decomposes into two components (decode.md §7.3):
    #   t_step_seq(B) = (c_orch_us + c_seq_us · B) · 1e-6
    # The composite gross host cost composes against the per-step hardware
    # window t_step_base = γ_pp · t_stage,with_kernel + t_LM via the
    # overlap factor seq_overlap_factor ρ_seq:
    #   t_step_user = t_step_base
    #               + max(0, t_step_seq - ρ_seq · t_step_base)
    #
    # Per-sequence component — PagedAttention block-table gather,
    # continuous-batching scheduler decisions, per-sequence sampling glue,
    # token-append + KV bookkeeping. Linear in B (one inner loop per active
    # sequence per step). Stack-dependent ranges for c_seq_us:
    # - C++/CUDA-graph + orchestrator (Dynamo+TRT): 5-22 µs/seq
    # - Mixed orchestrator + Python (Dynamo+SGLang): not measured; 25-50 µs/seq
    #   is the expectation from its Python share, and dynamo_sglang.json ships
    #   5 µs/seq as an unmeasured starting point
    # - Raw C++ runtime (raw TRT-LLM): 50-100 µs/seq
    # - Aggressively fused C++: ~10 µs/seq lower bound
    # - Python-heavy (vLLM, SGLang eager): 30-60 µs/seq
    c_seq_us: float = 0.0

    # Per-step orchestration component — B-independent per-step host floor:
    # CUDA-Graph launch decision, scheduler tick, output framing, KV
    # block-table refresh, sampling-decision glue that runs between graph
    # launches. Fires once per decode step regardless of B (unlike c_seq_us
    # which scales with active-sequence count). Survives CUDA-Graph
    # absorption — these paths run between graph replays, not during them.
    # Default 0 (legacy roofline). Stack-dependent calibration anchors
    # pending; the c_step / Kimi-K2.5/Dynamo+vLLM panel-(d) ~10 ms gap is
    # the primary empirical motivator.
    c_orch_us: float = 0.0

    # Fraction of t_step_seq hidden behind GPU compute. Same physics
    # as kernel_overlap_factor (below) but applied to host-side per-sequence
    # work rather than per-kernel dispatch. 1.0 (default) = full CUDA-
    # Graph-replay overlap — CPU runs ahead, host work hides until it
    # exceeds the per-step GPU time. 0.0 = eager-mode serialization,
    # host work always blocks. Caveat: only modulates the *hideable*
    # portion; t_step_seq remains a hard floor when it exceeds
    # t_step_base regardless of this knob.
    seq_overlap_factor: float = 1.0

    # Per-kernel dispatch budget (decode.md §7.1).
    #   t_stage_kernel = tau_launch * (k_compute + k_collective + k_pp_hop)
    # Production-realistic anchors:
    # - CUDA Graphs replay (Dynamo / TRT-LLM): ~1.5 us
    # - Eager-mode PyTorch / Python serving: ~7 us
    # - SGLang Python paths: ~12 us
    kernel_launch_us: float = 1.5

    # Kernel-fanout assumptions per layer (decode.md §6.3.2). After
    # typical fusion: ~10 compute kernels per layer, 2 per NCCL
    # collective call, 2 per PP-hop (1 send + 1 recv unless fused).
    kernels_per_layer_compute: int = 10
    kernels_per_collective_call: int = 2
    kernels_per_pp_hop: int = 2

    # Fraction of t_stage_kernel hidden behind GPU compute (decode.md §7.1).
    # 1.0 = full async overlap (CUDA-Graph replay steady-state on
    # TensorRT-LLM / vLLM / SGLang where the CPU runs ahead). Eager-mode
    # PyTorch sees ~0.3-0.6 because the Python interpreter breaks the
    # CPU-runs-ahead invariant. Caveat: kernel_overlap_factor only modulates
    # the *hideable* portion; t_stage_kernel remains a hard floor when it
    # exceeds t_stage_GPU regardless of this knob. The "kernel" in the
    # name distinguishes this from the other host-side overlap factors
    # (seq_overlap_factor for per-sequence host work, and a future
    # per-step host floor); together they form the "SW overhead" umbrella.
    kernel_overlap_factor: float = 1.0

    # ── Framework execution-mode choices ───────────────────────────────
    # MoE All-to-All data-flow pattern under DP-attention (decode.md §5.2).
    #   "gather"  — gather-then-dispatch (default); dispatch on full B.
    #               Per-rank dispatch payload = B*k*H*b. Conservative
    #               ceiling shipped by general-purpose MoE backends.
    #   "scatter" — scatter-direct; no AG before MoE. Dispatch operates
    #               on per-rank attention-sharded tokens of size B/G_TP.
    #               ~G_TP× payload reduction. Production DSv3/R1 pattern
    #               when DeepEP-style backends are in use. Requires
    #               attention_mode="dp" (no-op otherwise).
    moe_a2a_pattern: str = "gather"

    # Sequence-parallel form of TP-attention (Megatron-LM "sequence
    # parallelism": the all-reduce after a tensor-parallel block is split
    # into a reduce-scatter there and an all-gather before the next block, so
    # between blocks each TP rank holds 1/G_TP of the group's tokens). With
    # whole experts on every device (co-located layout) and
    # moe_a2a_pattern="scatter", a MoE layer then dispatches each rank's own
    # tokens and needs no all-reduce after the experts: one all-reduce
    # equivalent (reduce-scatter + all-gather) per MoE layer instead of two,
    # and a dispatch payload of B_g/G_TP tokens per rank. This is the
    # "TP4 with SP" attention of the DeepSeek-V3 report (arXiv:2412.19437,
    # section 3.4). Not the SP axis of PartitionSpec, which is ring / context
    # parallelism. Default False: every TP-attention layer prices two
    # all-reduces and a whole-group dispatch, as before.
    tp_sequence_parallel: bool = False

    # Peers one rank of a MoE all-to-all starts per start-up round. 1
    # (default) is pairwise direct-send, one start-up per peer:
    # (G_EP - 1) * alpha. A larger value models sends posted concurrently
    # (direct point-to-point RDMA, e.g. DeepEP's low-latency kernels):
    # ceil((G_EP - 1) / fanout) * alpha. 0 means all peers at once. The byte
    # term is unchanged.
    ep_a2a_fanout: int = 1

    # Per-step host work per device group instead of per replica. A replica
    # whose attention runs as D_batch independent groups (orthogonal EP
    # groups, or the attention groups of a grouped co-located layout) may
    # run one serving loop per group; then c_seq is paid for the group's
    # sequences, B / D_batch, not for all B. Default False (one loop per
    # replica).
    host_per_group: bool = False

    # Redundant experts: extra expert slots that hold copies of high-load
    # experts (and of a shared expert routed like the others), so that the
    # expert group can be larger than the model's expert count and every
    # device sees about the same number of tokens. The DeepSeek-V3 report
    # (arXiv:2412.19437, section 3.4) deploys 32 of them in its prefill unit
    # (EP32, nine slots per device) and 64 in its decode unit (EP320, one
    # slot per device). Slots are `n_experts + n_redundant_experts`: the
    # expert weights held, the bound on EP and the share of a device's
    # experts a batch touches all use the slot count, with load taken as
    # balanced across slots. Default 0: slots are the model's experts.
    n_redundant_experts: int = 0

    # Width of the MoE combine, in bytes per exchanged value, when it differs
    # from the dispatch. The dispatch (unless ep_dispatch_bytes_per_elem says
    # otherwise) and every other activation payload are priced at the model's
    # activation width; a stack that returns expert
    # outputs at a wider format than it sends expert inputs sets this. DeepEP
    # dispatches at 8 bits and combines at 16 (arXiv:2505.09343, section
    # 2.3.2: "(1 Byte + 2 Bytes) x 32 x 9 x 7K"). Half of the
    # `n_EP_collectives` calls of a MoE layer are combines. None (default):
    # the combine is as wide as the dispatch.
    ep_combine_bytes_per_elem: Optional[float] = None

    # Width of the MoE dispatch, in bytes per exchanged value, when it differs
    # from the model's activation width: a quantized dispatch carries its
    # scales. DeepSeek's FP8 recipe scales activations per token per 128
    # channels (arXiv:2412.19437, section 3.3.2) and dispatches them in FP8
    # (section 3.3.3); DeepGEMM takes those scales as FP32 on SM90 and as
    # packed UE8M0 on SM100 (DeepGEMM README, "Notices"). So 1 + 4/128 =
    # 1.03125 for one FP32 scale per 128 values, 1 + 1/128 = 1.0078125 for
    # UE8M0. None (default): the model's activation width. A combine left at
    # None is as wide as the dispatch.
    ep_dispatch_bytes_per_elem: Optional[float] = None

    # Whether a model's shared experts (MoESpec.n_shared_experts) travel in
    # the expert all-to-all. True (default, the previous behaviour): every one
    # of the k_active experts is a dispatched copy, as in DeepSeek's own
    # decode deployment, which treats the shared expert as a routed one that
    # every token selects (arXiv:2412.19437, section 3.4.2) and prices its
    # all-to-all with 9 experts per token (arXiv:2505.09343, section 2.3.2).
    # False: the shared experts run on the token's own rank and only the
    # k_active - n_shared_experts routed copies are dispatched and combined.
    # Also decides where the shared experts' weights sit: among the expert
    # slots when dispatched (one copy, taking a redundant slot first); when
    # local, by the engine's rule in shared_expert_split below. Compute and the
    # collective counts are unchanged.
    ep_dispatch_shared_experts: bool = True
    # Where a locally computed shared expert sits (ep_dispatch_shared_experts
    # False; a dispatched one is among the expert slots). Engine rules:
    #   "attention" (default) — split like attention: TP under TP-attention,
    #       whole on every rank under DP-attention (TensorRT-LLM,
    #       _compute_shared_expert_tp_size: 1 under attention DP, else
    #       gcd(I_sh / block, TP)).
    #   "a2a_replicated" — whole on every rank when the expert all-to-all
    #       backend is on (moe_a2a_pattern "scatter", EP > 1), split by TP
    #       otherwise (SGLang deepseek_v2.py: parallel_group "replicated" for
    #       every all-to-all backend, "tp" without one).
    #   "sp_replicated" — whole on every rank under sequence-parallel MoE (the
    #       all-to-all backend with several attention groups: scatter, EP > 1,
    #       D_batch > 1), split like attention otherwise (vLLM: disable_tp when
    #       use_sequence_parallel_moe, which needs EP, TP > 1 and DP > 1).
    shared_expert_split: str = "attention"

    # Dual micro-batch overlap (DeepSeek-V3 report, arXiv:2412.19437, section
    # 3.4): a device group splits the sequences of a stage pass into two
    # micro-batches and runs them interleaved, so that the exchanges of one
    # run while the devices work on the other. The value is the fraction of
    # the local time behind which exchanges hide:
    #     t_stage = t_local + max(0, t_comm - factor * t_local)
    # over the two passes together, so 1.0 is the best case of the schedule,
    # max(t_local, t_comm), and a smaller value a schedule whose phases do not
    # line up. Any value above 0 runs two passes, and every per-pass cost is
    # then paid twice at half the batch (weights read twice, start-up of every
    # collective twice, kernel launches twice, Tensor Core efficiency at the
    # half batch); `comm_overlap_factor` does not enter. Takes effect when a
    # device group holds at least two sequences (decode) or two requests
    # (batched prefill). Neither DeepSeek paper gives a measured value.
    # Default 0.0: one pass, `comm_overlap_factor` as before.
    microbatch_overlap_factor: float = 0.0

    # MLA execution mode (attention.md §3.5). Inert when model has no
    # MLA extension (`model.mla is None`).
    #   "absorbed"     — production default. Folds W_UK / W_UV into Q / O
    #                    at compile time so attention runs in d_c-dim
    #                    latent space. Used by NVIDIA TensorRT-LLM and
    #                    SGLang's DSv3 path.
    #   "materialized" — reference / CPU-fallback mode. Reconstructs
    #                    per-head K, V from the latent each step.
    mla_mode: str = "absorbed"

    # In-network collectives opt-out. When True (default), every crossbar
    # tier that declares inc != "none" offers the INC primitives (n_alpha
    # collapse + BW-eff doubling for AR) as a candidate, per phase of the
    # hierarchical schedule on multi-tier chains, and the dispatcher uses
    # whichever of INC and the software schedule is cheaper. Set False to
    # force software ring/tree — useful for A/B measurements.
    inc_enabled: bool = True

    # ── Collective algorithm selection (decode.md §5.5; §5.7) ──────────
    # Per-collective-class algorithm name. Values are strings drawn from
    # `core/primitives/dispatch.enumerate_options()`'s output for each op.
    # The framework's `optimize_collective_algorithms` resolves the
    # special value "auto" by enumerating cost-model options and picking
    # `min(cost)`; INC is one of the options when `inc_enabled` and the
    # fabric offers it (see `core/collective_algo_opt.py` policy).
    #
    # Available options per op (from primitives/dispatch.py):
    #   TP all-reduce (tp_algorithm_*):
    #     "ring"  — bandwidth-optimal at large M; default fallback.
    #     "tree"  — alpha-optimal at small M; literal P=1 binomial tree.
    #     "tree_pipelined" — pipelined variant of tree (lower alpha at large M).
    #     "inc"   — in-network reduction when fabric supports it (NVLS,
    #               IB SHARP, etc.). Picked by the optimizer when it is the
    #               cheapest option (`inc_enabled` and a crossed tier with
    #               inc != "none").
    #     "auto"  — resolve via cost model (requires
    #               `optimize_collective_algorithms` before calculator.run()).
    #   EP MoE A2A (ep_algorithm_*):
    #     "ring"  — pairwise direct-send (= "pairwise" in some frameworks).
    #     "inc"   — hardware A2A acceleration (only on tiers with inc=="hw_a2a").
    #     "auto"  — resolve via cost model.
    #   Torus (torus_algorithm):
    #     "ring"  — dim-by-dim ring on torus fabrics.
    #     "swing" — RESERVED (raises NotImplementedError).
    #     "auto"  — resolve via cost model (only "ring" available today).
    #
    # Per-stack JSONs in `database/framework/` typically default to "auto",
    # forcing the optimizer to pick the right algorithm for the
    # (workload × system × group size) cell. `FrameworkSpec.default()`
    # uses "ring" so the calculator runs out-of-box without an optimizer
    # pass (pure roofline).
    tp_algorithm_decode: str = "ring"
    tp_algorithm_prefill: str = "ring"
    ep_algorithm_decode: str = "ring"
    ep_algorithm_prefill: str = "ring"
    torus_algorithm: str = "ring"

    # Sub-torus admission policy for collectives on torus / k-D-mesh fabrics.
    # Decides which group sizes G can be laid out as a sub-torus and so walk
    # the dim-decomposed ring; the rest fall back to a conservative flat-ring
    # bound. "prefix" (default) admits only whole leading axes — on a
    # (16,16,16) pod that is G ∈ {16, 256, 4096}. "greedy" also admits
    # layouts that split the final axis (G=64 → (16,4)), modeling a job
    # placed on a sub-box rather than on whole axes. Inert on crossbar
    # fabrics. See `core/primitives/dispatch._align_to_dims`.
    torus_align_policy: str = "prefix"

    # Sequence-parallel (ring attention) variant used by decode. Inert when
    # SP = 1. "pass_q" (default) sends the new token's query round the ring
    # and merges the partial attention outputs; "pass_kv" all-gathers the
    # whole KV cache on every layer. The context-parallelism paper
    # (arXiv:2411.01783) uses pass-Q for decode and pass-KV for full
    # prefill; prefill here is always pass-KV.
    sp_decode_mode: str = "pass_q"

    # ── Per-layer collective call counts (decode.md §5.5) ──────────────
    # How many NCCL API calls fire per transformer layer per microbatch.
    # Defaults match the canonical TP-attention transformer:
    #   - 2 TP all-reduces per layer (post-attn + post-FFN). Custom-fused
    #     stacks may reduce this to 1 via sequence-parallel rewrites.
    #   - 2 EP MoE A2A calls per MoE layer (dispatch + combine).
    #   - 1 SP all-gather per layer (with ring SP — only shipped variant
    #     per `collectives/01_collective_algorithms.md §6`).
    # Counts are zeroed dynamically in `_t_kernel_per_microbatch` when the
    # corresponding parallelism axis is 1 (no collective fires).
    n_TP_collectives: int = 2
    n_EP_collectives: int = 2
    n_SP_collectives: int = 1

    # ── Attention dispatch + TP/EP physical overlay (Phase H) ──────────
    # Per-stack defaults for two cross-cutting choices that affect every
    # downstream sharding factor (D_attn, D_kv, D_exp, N_replica). Both
    # are stack-axis decisions captured here so PartitionSpec can stay
    # purely numeric (PP/TP/EP/SP). The cross-spec invariant
    # (tp_ep_layout='co_located' forces attention_mode='dp' AND TP == EP)
    # is enforced by sharding_factors.compose_check(partition, framework).
    #
    # attention_mode (dispatch policy for the attention block):
    #   "tp" — head-shard the K, V matrices across the TP group; per-rank
    #          KV scales as 1/G_TP. Default for non-MLA models.
    #   "dp" — replicate Q / K / V projection weights and shard the batch
    #          across the TP-as-DP-attn group; per-rank KV scales as
    #          1/G_TP via user split. Production-default for MLA models
    #          on Dynamo-orchestrator stacks (TP-attn buys no KV
    #          reduction for MLA — attention.md §3.6).
    #
    # tp_ep_layout (whether TP and EP groups overlay on the same physical GPUs):
    #   "orthogonal" — TP and EP are independent axes. Replica spans
    #                  PP*TP*EP*SP devices. Default for raw-TRT and other
    #                  stacks that don't co-locate.
    #   "co_located" — TP and EP overlay on the same GPU set (TP == EP).
    #                  Replica spans PP*max(TP,EP)*SP devices. Required by
    #                  DeepEP-style scatter-direct dispatch. Production-
    #                  default for Dynamo+TRT/SGLang on MoE models.
    attention_mode: str = "tp"
    tp_ep_layout: str = "orthogonal"

    # ── Comm/compute overlap (decode.md §6.2) ──────────────────────────
    # Fraction ρ_comm of GPU compute time used to hide collective comm
    # (distinct from `kernel_overlap_factor` which is the kernel-launch-vs-GPU overlap):
    #
    #   t_stage = t_local + max(0, t_comm - ρ_comm * t_local)
    #
    # ρ_comm = 0 → strict serialization (conservative roofline default).
    # ρ_comm = 1 → full async overlap (NCCL streams hide comm completely).
    # Production CUDA-Graph stacks (TRT-LLM / SGLang) typically achieve
    # 0.4–0.7 in steady-state decode; eager-mode stacks see ~0.0–0.3.
    comm_overlap_factor: float = 0.0

    def __post_init__(self) -> None:
        # The calculators read an exchange width as `width or b`, so a zero
        # would silently price the activation width; refuse it here, which
        # also covers dataclasses.replace (MCP overrides, sweeps).
        for name in ("ep_dispatch_bytes_per_elem", "ep_combine_bytes_per_elem"):
            v = getattr(self, name)
            if v is None:
                continue
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
                raise ValueError(f"FrameworkSpec.{name} must be a positive number or None, got {v!r}")

    @classmethod
    def default(cls) -> "FrameworkSpec":
        """Neutral / no-overhead defaults — matches the legacy TuningSpec
        defaults before the framework split. Algorithms are concrete
        ("ring" everywhere) so the calculator runs out-of-box without
        requiring an `optimize_collective_algorithms` pass — pure roofline.
        Use a per-stack JSON (e.g. `load_framework_from_db("dynamo_trt")`)
        when modeling a production stack; those JSONs default to
        algorithm="auto" so the optimizer selects per cell.
        """
        return cls(name="default")
