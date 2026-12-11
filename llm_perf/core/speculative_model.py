"""Speculative decoding on top of the decode step (decode.md §8).

One speculative step is

    t_spec = t_draft + t_verify_GPU + max(0, t_host − ρ_seq · (t_draft + t_verify_GPU))
    t_host = c_orch + c_seq · B_host · n_verify

  - `t_verify_GPU`: the model's pass over `n_verify` query tokens per sequence
    (`n_draft + 1` for a chain), priced by the same step functions as a
    decode step with `q_tokens = n_verify`. Compute, activation payloads, the
    touched experts and the LM head grow with the query tokens; dense weights
    are read once and each sequence's cache once per layer.
  - `t_draft`: the drafter's passes at the decode batch, one token per
    sequence each. A draft pass of `layers` model-equivalent layers costs
    that many layers of the plain decode step (a layer's share of the stage
    time, launches included); each drafted token adds `head` output-head
    passes of the plain step's LM head.
  - host work: the per-step floor `c_orch` is paid once per speculative step;
    the per-sequence term `c_seq · B_host` is paid per checked token, i.e.
    `n_verify` times. Both constants are fitted on plain steps, where a
    sequence handles one token, so per sequence and per token cannot be told
    apart there; per checked token is the reading the measured MTP rows favour
    (sandbox/studies/speculative/options_sensitivity.py). The total hides
    behind the step's GPU time as in a plain step.

The step emits `N = 1 + p + ... + p^n_draft` tokens on average, so the time
per output token is `t_spec / N`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ..specs.framework_spec import FrameworkSpec
from ..specs.model_spec import LlmModelSpec
from ..specs.partition_spec import PartitionSpec
from ..specs.system_spec import SystemSpec
from ..specs.tuner_spec import TuningSpec
from .decode_model import (
    LatencyResults,
    compute_comm,
    compute_flops,
    compute_latency,
    compute_traffic,
)
from .primitives.speculative import DraftPlan, draft_plan


@dataclass
class SpeculativeResults:
    method: str
    n_draft: int
    n_verify: int
    p_accept: float
    N_tok_per_step: float     # expected tokens emitted per speculative step
    t_draft: float            # draft passes per step (s)
    t_draft_layers: float     #   of which model-equivalent layers
    t_draft_heads: float      #   of which output heads
    t_verify: float           # verify pass on the GPU: PP stages + LM head (s)
    t_host: float             # gross host work per speculative step (s)
    t_host_excess: float      # host work not hidden behind the step's GPU time (s)
    t_step_spec: float        # one speculative step (s)
    TPOT_spec: float          # t_step_spec / N_tok_per_step (s)
    TPOT_plain: float         # the plain decode step at the same batch (s)
    speedup: float            # TPOT_plain / TPOT_spec
    verify: LatencyResults    # the verify pass priced as a step of n_verify query tokens


def _stage_with_kernel(lat: LatencyResults, framework: FrameworkSpec) -> float:
    """GPU stage time plus the launch budget it does not hide (decode.md §7.1)."""
    rho_kernel = framework.kernel_overlap_factor
    return lat.t_stage + max(0.0, lat.t_kernel - rho_kernel * lat.t_stage)


def compute_speculative(
    model: LlmModelSpec,
    system: SystemSpec,
    partition: PartitionSpec,
    tuner: TuningSpec,
    framework: FrameworkSpec,
    plain: LatencyResults,
    plan: Optional[DraftPlan] = None,
) -> Optional[SpeculativeResults]:
    """Speculative step for the tuner's setting, or None when speculation is off.

    `plain` is the decode step at the same batch (`compute_latency` with one
    query token per sequence); the draft passes are priced from it.
    """
    plan = plan if plan is not None else draft_plan(tuner)
    if plan is None:
        return None
    q = float(plan.n_verify)

    # Verify pass: the decode step with q query tokens per sequence.
    flops_v = compute_flops(model, partition, tuner, framework, q_tokens=q)
    traffic_v = compute_traffic(model, partition, tuner, framework, q_tokens=q)
    comm_v = compute_comm(model, system, partition, tuner, framework, q_tokens=q)
    verify = compute_latency(model, system, partition, tuner, framework, flops_v, traffic_v, comm_v, q_tokens=q)
    t_verify = verify.pp_traversal_factor * _stage_with_kernel(verify, framework) + verify.t_LM

    # Draft passes at the plain step's batch, one token per sequence each.
    layers_per_stage = model.L / max(1, partition.PP)
    t_layer = _stage_with_kernel(plain, framework) / layers_per_stage if layers_per_stage > 0 else 0.0
    t_draft_layers = plan.layer_passes * t_layer
    t_draft_heads = plan.head_passes * plain.t_LM
    t_draft = t_draft_layers + t_draft_heads

    # Host work: the per-step floor once, the per-sequence term per checked
    # token (decode.md §8.5); hidden behind the step's GPU time.
    t_host_orch = framework.c_orch_us * 1e-6
    t_host = t_host_orch + q * (plain.t_step_seq - t_host_orch)
    t_gpu = t_draft + t_verify
    t_host_excess = max(0.0, t_host - framework.seq_overlap_factor * t_gpu)
    t_step_spec = t_gpu + t_host_excess

    N = plan.tokens_per_step
    TPOT_spec = t_step_spec / N
    return SpeculativeResults(
        method=plan.method, n_draft=plan.n_draft, n_verify=plan.n_verify, p_accept=plan.p_accept,
        N_tok_per_step=N,
        t_draft=t_draft, t_draft_layers=t_draft_layers, t_draft_heads=t_draft_heads,
        t_verify=t_verify, t_host=t_host, t_host_excess=t_host_excess,
        t_step_spec=t_step_spec, TPOT_spec=TPOT_spec, TPOT_plain=plain.TPOT,
        speedup=plain.TPOT / TPOT_spec if TPOT_spec > 0 else 0.0,
        verify=verify,
    )
