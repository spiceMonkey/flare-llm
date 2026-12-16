"""Weight (θ) footprint and per-step traffic primitives — per-device bytes.

This module hosts two complementary quantities for the transformer-weights
(θ) bookkeeping. They share most of the same algebra but differ in one
crucial place for MoE — see `moe_weight_traffic_bytes` below.

──────────────────────────────────────────────────────────────────────────
Footprint vs. traffic
──────────────────────────────────────────────────────────────────────────

* **Footprint (`M_θ`)** — maximum resident set in HBM. Must hold *every*
  expert weight even if a given step touches only some of them, because
  the *next* step might select any expert. Used by `compute_memory`.

* **Per-step traffic (`T_θ`)** — bytes actually loaded into the compute
  pipeline this step. For dense weights (attention, dense-FFN) traffic
  equals footprint (every weight is read every step). For MoE expert
  weights traffic depends on which experts the current batch actually
  selects: at small B, only ~B·k_active expert-touch events fire and
  most expert weights sit idle in HBM that step; at large enough B,
  the touched fraction → 1 and traffic converges to the full footprint,
  which it never exceeds. Used by `compute_traffic`.

The decode roofline gates per-step compute against `T_θ / BW_HBM`, so
using the footprint as the traffic surrogate (the historical default,
exact for dense models) over-counts t_mem for MoE at small B.

──────────────────────────────────────────────────────────────────────────
Splits
──────────────────────────────────────────────────────────────────────────

Dense and MoE layers share the same attention projections (Q,K,V,O) but
differ in the FFN: dense always TP-shards the FFN; MoE shards experts by
D_exp (= TP*EP under orthogonal tp_ep_layout, EP under co-located).

All functions return bytes on one device (D-factor and PP aware). The
abstract divisors D_attn / D_exp / D_emb are resolved from the
PartitionSpec via `sharding_factors`; see `notation.md §1` and `decode.md
§1.4`. Embedding bytes are returned separately because they're outside
the layer loop.
"""

import math

from ...specs.framework_spec import FrameworkSpec
from ...specs.model_spec import LlmModelSpec
from ...specs.partition_spec import PartitionSpec
from .sharding_factors import D_attn, D_batch, D_emb, D_exp, expert_slots


def _split_layers(model: LlmModelSpec) -> tuple[int, int, int, int]:
    """Return (L_dense, L_moe, N_exp, I_moe) with the same clamp
    logic that core/memory_model.py and core/traffic_model.py apply."""
    L = model.L
    if model.moe is not None:
        L_moe = model.moe.n_moe_layers if model.moe.n_moe_layers else L
        L_dense = L - L_moe
        N_exp = max(1, model.moe.n_experts)
        I_moe = model.moe.I_moe
    else:
        L_moe = 0
        L_dense = L
        N_exp = 1
        I_moe = 0
    return L_dense, L_moe, N_exp, I_moe


def _per_layer_attn_params(model: LlmModelSpec) -> float:
    """Per-layer attention parameter count (cluster-total, before sharding).

    GQA / MHA: `2·H·H_q + 2·H·H_kv`, with H_q = H unless the model states a
    head_dim (the §2.3 form `2H² + 2HH_kv`, reducing to `4H²` at MHA
    limit). MLA: sum of six matrices from `attention.md §3.3`, computed
    via `MLASpec.per_layer_attn_params`.
    """
    if model.mla is not None:
        return float(model.mla.per_layer_attn_params(model.H, model.n_q))
    if model.attn_params_per_layer is not None:
        return float(model.attn_params_per_layer)   # an explicit attention shape states its own count
    H = model.H
    H_kv = model.H_kv()
    return 2 * H * model.H_q() + 2 * H * H_kv      # W_Q and W_O are H x H_q; H_q = H unless head_dim is set


def _per_layer_attn_params_per_device(
    model: LlmModelSpec, partition: PartitionSpec, framework: FrameworkSpec
) -> float:
    """Per-device per-layer attention parameter count (after sharding).

    Branches on attention variant and mode:
    - GQA / MHA all modes, MLA + DP-attn:  `_per_layer_attn_params(model) / D_attn`
      (existing convention — `D_attn = TP` under TP-attn, `1` under DP-attn).
    - MLA + TP-attn: down-projections (W_DQ, W_DKV) are not head-structured
      and stay replicated on every rank, while up-projections (W_UQ, W_UK,
      W_UV, W_O) are head-sharded by G_TP. Returns
      `replicated + shardable / G_TP`. See `attention.md §3.6`.
    """
    if model.mla is not None and framework.attention_mode == "tp":
        H, n_q = model.H, model.n_q
        P_repl = model.mla.per_layer_attn_params_replicated(H, n_q)
        P_shrd = model.mla.per_layer_attn_params_shardable(H, n_q)
        return P_repl + P_shrd / partition.TP
    return _per_layer_attn_params(model) / D_attn(partition, framework)


def dense_weight_bytes(
    model: LlmModelSpec, partition: PartitionSpec, framework: FrameworkSpec
) -> float:
    """Per-device weight bytes for the dense-layer slice of the model.

        M_theta_dense = (L_dense / PP) · (attn_per_device + 3HI_dense/TP) · b

    where `attn_per_device` is the per-device per-layer attention parameter
    count from `_per_layer_attn_params_per_device` (handles GQA / MHA's
    P/D_attn and MLA's TP-attn-aware shardable / replicated split).
    Dense FFN always uses /TP regardless of tp_ep_layout.
    """
    L = model.L
    if model.moe is not None:
        L_moe = model.moe.n_moe_layers if model.moe.n_moe_layers else L
        L_dense = L - L_moe
    else:
        L_dense = L

    H = model.H
    I_dense = model.I_dense
    b = model.bytes_per_param
    PP = partition.PP
    d_exp_dense = D_exp(partition, framework, layer_kind="dense")

    P_attn_dev = _per_layer_attn_params_per_device(model, partition, framework)

    return (L_dense / PP) * (
        P_attn_dev + (3 * H * I_dense) / d_exp_dense
    ) * b


def _shared_expert_params_per_device(
    model: LlmModelSpec,
    partition: PartitionSpec,
    framework: FrameworkSpec,
    d_exp_moe: int,
) -> float:
    """Per-layer shared-expert parameters one device holds (and reads every step).

        P_sh = N_sh · 3·H·I_sh / D_sh

    I_sh = `MoESpec.shared_width` (I_moe unless the model states its own).
    Where the shared experts sit follows how the stack runs them:
      - sent through the all-to-all like a routed expert
        (`FrameworkSpec.ep_dispatch_shared_experts` True; DeepSeek-V3 report,
        section 3.4.2): one copy among the expert group's slots, D_sh = D_exp
        (see `_routed_slots` for the redundant slot it takes);
      - computed on the token's own rank: by the engine's rule,
        `FrameworkSpec.shared_expert_split`:
          "attention"      D_sh = D_attn (TensorRT-LLM);
          "a2a_replicated" D_sh = 1 with the all-to-all backend (scatter,
                           EP > 1), else TP (SGLang);
          "sp_replicated"  D_sh = 1 under sequence-parallel MoE (scatter,
                           EP > 1, D_batch > 1), else D_attn (vLLM).
    """
    n_sh = model.moe.n_shared_experts
    a2a = framework.moe_a2a_pattern == "scatter" and partition.EP > 1
    rule = getattr(framework, "shared_expert_split", "attention")
    if getattr(framework, "ep_dispatch_shared_experts", True):
        d_sh = d_exp_moe
    elif rule == "a2a_replicated":
        d_sh = 1 if a2a else partition.TP
    elif rule == "sp_replicated" and a2a and D_batch(partition, framework) > 1:
        d_sh = 1
    else:
        d_sh = D_attn(partition, framework)
    return n_sh * 3 * model.H * model.moe.shared_width / d_sh


def _routed_slots(model: LlmModelSpec, framework: FrameworkSpec, n_slot: int) -> int:
    """Expert slots that hold routed experts. A dispatched shared expert takes
    redundant slots when the deployment has them (the DeepSeek-V3 decode unit's
    64 extra slots hold redundant and shared experts), so up to N_sh of the
    `n_redundant_experts` slots are its; otherwise every slot is routed."""
    if not getattr(framework, "ep_dispatch_shared_experts", True):
        return n_slot
    n_red = max(0, int(getattr(framework, "n_redundant_experts", 0)))
    return n_slot - min(model.moe.n_shared_experts, n_red)


def moe_weight_bytes(
    model: LlmModelSpec, partition: PartitionSpec, framework: FrameworkSpec
) -> float:
    """Per-device weight footprint (M_θ) for the MoE-layer slice.

        M_theta_moe = (L_moe / PP) · (attn_per_device · b + 3HI_moe·N_exp/D_exp · b_exp)

    with b_exp = `model.expert_bytes()` (the experts' own precision when
    `MoESpec.expert_bytes_per_param` is set, else b). With shared experts
    (`MoESpec.n_shared_experts` > 0) the expert term counts the routed slots
    only and the shared experts are a term of their own at the model width:

        + P_sh · b      (P_sh from `_shared_expert_params_per_device`)

    This is the *maximum resident set* required in HBM — every expert
    weight must be held even if a given step touches only some of them
    (the next step may select any expert). For per-step **traffic**
    (bytes loaded into the compute pipeline this step), use
    `moe_weight_traffic_bytes(...)` which applies the expectation-of-
    touched-experts correction.

    Returns 0.0 for dense-only models.
    """
    if model.moe is None:
        return 0.0

    L = model.L
    L_moe = model.moe.n_moe_layers if model.moe.n_moe_layers else L
    N_exp = expert_slots(model, framework)   # slots: the model's experts plus redundant copies
    I_moe = model.moe.I_moe

    H = model.H
    b = model.bytes_per_param
    PP = partition.PP
    d_exp_moe = D_exp(partition, framework, layer_kind="moe", n_exp_cap=N_exp)

    P_attn_dev = _per_layer_attn_params_per_device(model, partition, framework)

    if model.moe.n_shared_experts > 0:
        # Routed slots at the experts' width, shared experts held whole at the model width.
        P_sh = _shared_expert_params_per_device(model, partition, framework, d_exp_moe)
        N_routed = _routed_slots(model, framework, N_exp)
        return (L_moe / PP) * (
            P_attn_dev * b + (3 * H * I_moe * N_routed) / d_exp_moe * model.expert_bytes() + P_sh * b
        )
    if model.moe.expert_bytes_per_param is None:
        return (L_moe / PP) * (
            P_attn_dev + (3 * H * I_moe * N_exp) / d_exp_moe
        ) * b
    # Experts stored at their own precision (MoESpec.expert_bytes_per_param).
    return (L_moe / PP) * (
        P_attn_dev * b + (3 * H * I_moe * N_exp) / d_exp_moe * model.expert_bytes()
    )


def moe_weight_traffic_bytes(
    model: LlmModelSpec,
    partition: PartitionSpec,
    framework: FrameworkSpec,
    B: float,
) -> float:
    """Per-device per-stage-pass **traffic** (T_θ) for the MoE-layer slice.

    Differs from `moe_weight_bytes` (the footprint) in the expert-FFN
    term: only the experts the current batch actually touches contribute
    to per-step HBM traffic. Attention projections and the router gate
    are read every step (no expert-selection masking) — those terms are
    identical to the footprint formula.

        T_theta_moe(B) =
            (L_moe / PP) · (attn_per_device + 3HI_moe · (N_exp/D_exp) · f_touched(B)) · b

    `N_exp/D_exp` is the expert population a rank holds (the footprint
    term; it may be fractional when experts are TP-sliced), and
    `f_touched` is the fraction of experts the batch reaches. Under the
    *uniform routing* assumption each token picks `k_active` distinct
    experts out of `N_exp`, so a given expert is missed by one token with
    probability `1 − k_active/N_exp` and by all `B` tokens with that to
    the power `B`:

        f_touched(B) = 1 − (1 − k_active / N_exp) ** B

    Every rank holding a slice of a touched expert reads its slice, so the
    same fraction applies to every rank whatever the TP/EP sharding — the
    traffic can never exceed the footprint. At small B (B·k_active ≪ N_exp)
    f_touched ≈ B·k_active/N_exp and traffic scales linearly with B; at
    large B it converges to the footprint formula. `B` is the batch one
    stage pass processes (the decode microbatch), and may be fractional.

    With shared experts (`MoESpec.n_shared_experts` > 0) the router picks
    k_routed = k_active − n_shared of the slots, so f_touched uses k_routed,
    and the shared experts are read in full every step at the model width:
    + P_sh · b (see `moe_weight_bytes`).

    The uniform-routing assumption is a known source of model inaccuracy:
    real production routers can exhibit hot-spotting (some experts touched
    more often than others) and load-balancing-loss anti-correlation;
    modeling that requires per-deployment routing statistics not generally
    available.

    Returns 0.0 for dense-only models.
    """
    if model.moe is None:
        return 0.0

    L = model.L
    L_moe = model.moe.n_moe_layers if model.moe.n_moe_layers else L
    N_exp = expert_slots(model, framework)   # slots: the model's experts plus redundant copies
    I_moe = model.moe.I_moe
    k_active = max(1, model.moe.k_active)

    H = model.H
    b = model.bytes_per_param
    PP = partition.PP
    d_exp_moe = D_exp(partition, framework, layer_kind="moe", n_exp_cap=N_exp)
    B = max(1.0, float(B))

    P_attn_dev = _per_layer_attn_params_per_device(model, partition, framework)

    # Fraction of experts reached by the batch under uniform routing.
    # log1p/expm1 keep the small-(k/N) and small-B regimes accurate.
    if k_active >= N_exp:
        f_touched = 1.0
    else:
        f_touched = -math.expm1(B * math.log1p(-k_active / N_exp))

    if model.moe.n_shared_experts > 0:
        # The router reaches k_routed of the slots; the shared experts are read in full every step.
        k_routed = max(1, model.moe.k_routed)
        N_routed = _routed_slots(model, framework, N_exp)
        f_routed = 1.0 if k_routed >= N_routed else -math.expm1(B * math.log1p(-k_routed / N_routed))
        P_sh = _shared_expert_params_per_device(model, partition, framework, d_exp_moe)
        return (L_moe / PP) * (
            P_attn_dev * b + (3 * H * I_moe * N_routed / d_exp_moe) * f_routed * model.expert_bytes() + P_sh * b
        )

    # Expert-FFN traffic is the touched fraction of the rank's expert footprint.
    if model.moe.expert_bytes_per_param is None:
        return (L_moe / PP) * (
            P_attn_dev + (3 * H * I_moe * N_exp / d_exp_moe) * f_touched
        ) * b
    # Experts stored at their own precision (MoESpec.expert_bytes_per_param).
    return (L_moe / PP) * (
        P_attn_dev * b + (3 * H * I_moe * N_exp / d_exp_moe) * f_touched * model.expert_bytes()
    )


def embedding_bytes(model: LlmModelSpec, partition: PartitionSpec, *, resident: bool = False) -> float:
    """Per-device bytes of one vocabulary matrix, or of all of them.

        M_embed = V · H / D_emb · b

    The matrix is sharded along the vocab dimension by D_emb (= TP under
    all configurations) and replicated across PP stages in the current
    convention — matches memory_model.py.

    The default is the one matrix a step reads: the LM head. With
    `resident=True` the result is what memory must hold, which is two
    matrices when the model does not tie its input embedding to the LM
    head (`LlmModelSpec.tied_embeddings` is False).
    """
    one = (model.vocab_size * model.H / D_emb(partition)) * model.bytes_per_param
    return one if (not resident or model.tied_embeddings) else 2 * one
