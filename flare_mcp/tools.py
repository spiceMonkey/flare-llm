"""The tools: each a pure function from an argument dict to a result dict, callable without the SDK.

`call_tool(name, args)` is what the server runs. It returns a `ToolResult` (the structured result and the same
JSON as text) or raises `ToolError` with a message the caller can act on. The server adds no model logic: every
number is the library's, converted to the units named in the field.
"""

from __future__ import annotations

import json
import warnings
from collections import Counter
from dataclasses import dataclass, fields
from typing import Any, Callable

from llm_perf import InferenceCalculator
from llm_perf.calculators.e2e_calculator import E2ECalculator
from llm_perf.calculators.prefill_calculator import PrefillCalculator
from llm_perf.core.primitives.partition_layout import replicas_in_system
from llm_perf.core.primitives.sharding_factors import N_replica
from llm_perf.specs.disagg_spec import DisaggSpec
from llm_perf.specs.overhead_spec import OverheadSpec
from llm_perf.specs.tuner_spec import TuningSpec
from llm_perf.utils.partition_enum import enumerate_partitions

from . import schemas
from .resolve import (
    ToolError, base_specs, calibration_presets, db_path, decode_tuner, finish, ids, library_commit, load,
    partition_of, prefill_tuner,
)
from .serialize import gb, json_safe, ms

__all__ = ["Tool", "ToolResult", "TOOLS", "call_tool", "ESTIMATE_NOTE", "DEFAULT_BATCHES", "MAX_SWEEP_RUNS"]

ESTIMATE_NOTE = "analytical model estimate, not a measurement"
DEFAULT_BATCHES = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
MAX_SWEEP_RUNS = 100_000


@dataclass(frozen=True)
class ToolResult:
    structured: dict[str, Any]
    text: str


@dataclass(frozen=True)
class Tool:
    name: str
    title: str
    description: str
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]
    handler: Callable[[dict[str, Any]], dict[str, Any]]


def _provenance(args: dict[str, Any], base) -> dict[str, Any]:
    out = {"estimate": ESTIMATE_NOTE, "library_commit": library_commit(),
           "calibration": base.calibration["preset"] if base.calibration else "none",
           "model": args["model"], "system": args["system"],
           "framework": base.framework.name if base.calibration else args.get("framework", "default"),
           "overrides": args.get("overrides") or {}}
    if base.calibration:
        out["calibration_detail"] = base.calibration
    return out


def _warnings(base, caught) -> list[str]:
    return list(base.notes) + sorted({str(w.message) for w in caught})


def _finish_json(out: dict[str, Any]) -> dict[str, Any]:
    nulls: dict[str, str] = {}
    out = json_safe(out, nulls)
    out["nulls"] = nulls
    return out


# ── catalog ────────────────────────────────────────────────────────────────────────────────────────────────

def _model_row(id_: str) -> dict[str, Any]:
    m = load("model", id_)
    moe = None
    if m.moe is not None:
        moe = {"experts": m.moe.n_experts, "active": m.moe.k_active,
               "moe_layers": m.moe.n_moe_layers if m.moe.n_moe_layers is not None else m.L,
               "shared_experts": m.moe.n_shared_experts, "shared_expert_width": m.moe.shared_width,
               "expert_bytes_per_param": m.expert_bytes(),
               "expert_reuse_share": m.moe.expert_reuse_share}
    return {"id": id_, "name": m.name, "layers": m.L, "hidden": m.H, "q_heads": m.n_q, "kv_heads": m.n_kv,
            "attention": "mla" if m.mla is not None else "gqa", "vocab": m.vocab_size, "max_context": m.max_seq_len,
            "bytes_per_param": m.bytes_per_param, "moe": moe}


def _system_row(id_: str) -> dict[str, Any]:
    s = load("system", id_)
    d = s.device
    tiers = d.get_tiers()
    return {"id": id_, "name": s.name, "devices": s.num_devices, "device": d.name, "peak_TFLOPs": d.peak_flops_TF,
            "memory_GB_per_device": sum(t.capacity_GB for t in tiers),
            "memory_tiers": [{"name": t.name, "capacity_GB": t.capacity_GB, "bandwidth_GBps": t.bandwidth_GBps}
                             for t in tiers],
            "fabrics": {name: [t.name for t in f.tiers] for name, f in s.fabrics.items()},
            "has_host_block": s.host is not None}


def _framework_row(id_: str) -> dict[str, Any]:
    f = load("framework", id_)
    return {"id": id_, "attention_mode": f.attention_mode, "tp_ep_layout": f.tp_ep_layout,
            "inc_enabled": f.inc_enabled, "c_seq_us": f.c_seq_us, "c_orch_us": f.c_orch_us,
            "kernel_launch_us": f.kernel_launch_us}


def _calibration_row(id_: str) -> dict[str, Any]:
    c = calibration_presets()[id_]
    return {"id": id_, "model": c["model"], "system": c["system"], "stack": c["stack"], "status": c["status"],
            "fit": c["fit"], "validated_layouts": c["validated_layouts"]}


_ROWS = {"model": ("models", _model_row), "system": ("systems", _system_row),
         "framework": ("frameworks", _framework_row), "calibration": ("calibrations", _calibration_row)}


def catalog(args: dict[str, Any]) -> dict[str, Any]:
    kinds = [args["kind"]] if args.get("kind") else list(_ROWS)
    return {_ROWS[k][0]: [_ROWS[k][1](i) for i in ids(k)] for k in kinds}


# ── describe ───────────────────────────────────────────────────────────────────────────────────────────────

def describe(args: dict[str, Any]) -> dict[str, Any]:
    kind, id_ = args["kind"], args["id"]
    if kind not in _ROWS:
        raise ToolError(f"unknown kind {kind!r}; the kinds are {sorted(_ROWS)}")
    if kind == "calibration":
        spec = load(kind, id_)
    else:
        with open(db_path(kind, id_), encoding="utf-8") as fh:
            spec = json.load(fh)
    return {"kind": kind, "id": id_, "spec": spec}


# ── decode: one run, and its numbers ───────────────────────────────────────────────────────────────────────

_PART_NAMES = {"roofline": None, "communication_exposed": "communication", "kernel_launch_exposed": "kernel launch",
               "lm_head": "LM head", "host_exposed": "host", "draft": "draft",
               "stages_local": None}


def _gpu_parts(lat, framework) -> dict[str, float]:
    """One pass on the GPU, split into parts that add up to its time (seconds): the roofline of every stage,
    the communication and the kernel launches not hidden behind it, and the LM head."""
    stages = lat.pp_traversal_factor
    launch = max(0.0, lat.t_kernel - framework.kernel_overlap_factor * lat.t_stage)
    return {"roofline": stages * lat.t_local,
            "communication_exposed": stages * (lat.t_stage - lat.t_local),
            "kernel_launch_exposed": stages * launch,
            "lm_head": lat.t_LM}


def _kind(lat) -> str:
    return "compute" if lat.t_compute_eff >= lat.t_mem else "memory"


def _bound_by(parts: dict[str, float], roofline_kind: str) -> str:
    top = max(parts, key=lambda k: parts[k])
    return _PART_NAMES[top] or roofline_kind


def _run_decode(sp):
    calc = InferenceCalculator(sp.model, sp.system, sp.partition, sp.tuner, sp.framework_resolved)
    return calc, calc.run()


def _decode_numbers(sp, calc, r) -> dict[str, Any]:
    """The headline of one decode run, in the library's units (seconds, tokens per second)."""
    fw, lat = sp.framework_resolved, r.latency
    spec = calc.speculative
    if spec is None:
        plain = _gpu_parts(lat, fw)
        plain["host_exposed"] = max(0.0, lat.t_step_user - sum(plain.values()))
        tpot, bound = lat.TPOT, _bound_by(plain, _kind(lat))
    else:
        parts = {"draft": spec.t_draft, **_gpu_parts(spec.verify, fw), "host_exposed": spec.t_host_excess}
        tpot, bound = spec.TPOT_spec, _bound_by(parts, _kind(spec.verify))
    n_rep = N_replica(sp.partition, fw)
    dp = replicas_in_system(sp.system, n_rep, stages=max(1, sp.partition.PP))
    B = sp.tuner.B_decode
    per_user = 1.0 / tpot if tpot > 0 else float("inf")
    return {"TPOT": tpot, "per_user": per_user, "per_gpu": B * per_user / n_rep, "total": dp * B * per_user,
            "fits": bool(r.memory.fits_in_HBM), "bound_by": bound, "n_rep": n_rep, "dp": dp}


def _headline(n: dict[str, Any]) -> dict[str, Any]:
    return {"TPOT_ms": ms(n["TPOT"]), "tokens_per_s_per_user": n["per_user"], "tokens_per_s_per_gpu": n["per_gpu"],
            "tokens_per_s_total": n["total"], "fits_in_memory": n["fits"], "bound_by": n["bound_by"]}


def decode(args: dict[str, Any]) -> dict[str, Any]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            base = base_specs(args)
            sp = finish(base, partition_of(args.get("partition")),
                        decode_tuner(args["context"], args["batch"], args.get("speculative")))
            calc, r = _run_decode(sp)
        except (ValueError, NotImplementedError) as e:
            raise ToolError(str(e)) from None
    fw = sp.framework_resolved
    lat, mem = r.latency, r.memory
    n = _decode_numbers(sp, calc, r)

    plain = _gpu_parts(lat, fw)
    plain["host_exposed"] = max(0.0, lat.t_step_user - sum(plain.values()))
    step = {"total": ms(lat.t_step_user), **{k: ms(v) for k, v in plain.items()}, "roofline_kind": _kind(lat)}

    spec = calc.speculative
    spec_out = None
    if spec is not None:
        verify = _gpu_parts(spec.verify, fw)
        spec_out = {
            "method": spec.method, "n_draft": spec.n_draft, "n_verify": spec.n_verify,
            "p_accept": spec.p_accept, "tokens_per_step": spec.N_tok_per_step,
            "TPOT_ms": ms(spec.TPOT_spec), "TPOT_plain_ms": ms(spec.TPOT_plain), "speedup": spec.speedup,
            "step_ms": {"total": ms(spec.t_step_spec), "draft": ms(spec.t_draft),
                        "draft_layers": ms(spec.t_draft_layers), "draft_heads": ms(spec.t_draft_heads),
                        "verify": ms(spec.t_verify), **{f"verify_{k}": ms(v) for k, v in verify.items()},
                        "verify_roofline_kind": _kind(spec.verify),
                        "host_gross": ms(spec.t_host), "host_exposed": ms(spec.t_host_excess)},
        }

    tiers = sp.system.device.get_tiers()
    resident = list(mem.M_resident_per_tier)
    out = {
        "headline": _headline(n),
        "step_ms": step,
        "speculative": spec_out,
        "memory_GB_per_device": {
            "weights": gb(mem.M_theta_device), "activations": gb(mem.M_act_device),
            "kv_cache": gb(mem.M_kv_device), "total": gb(mem.M_total_device),
            "capacity": sum(t.capacity_GB for t in tiers), "fits": bool(mem.fits_in_HBM),
            "tiers": [{"name": t.name, "resident": gb(resident[i]) if i < len(resident) else None,
                       "capacity": t.capacity_GB} for i, t in enumerate(tiers)],
        },
        "partition": {"PP": sp.partition.PP, "TP": sp.partition.TP, "EP": sp.partition.EP, "SP": sp.partition.SP,
                      "devices_per_replica": n["n_rep"], "replicas": n["dp"], "num_devices": sp.system.num_devices,
                      "attention_mode": fw.attention_mode, "tp_ep_layout": fw.tp_ep_layout,
                      "batch_per_replica": sp.tuner.B_decode, "context": sp.tuner.S_decode},
        "algorithms": {f.name: getattr(fw, f.name) for f in fields(fw) if "algorithm" in f.name},
        "warnings": _warnings(base, caught),
        "provenance": _provenance(args, base),
    }
    return _finish_json(out)


# ── prefill ────────────────────────────────────────────────────────────────────────────────────────────────

def prefill(args: dict[str, Any]) -> dict[str, Any]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            base = base_specs(args)
            tuner = prefill_tuner(args["prompt"], args.get("batch", 1), args.get("chunk_size", 0))
            sp = finish(base, partition_of(args.get("partition")), tuner)
            r = PrefillCalculator(sp.model, sp.system, sp.partition, sp.tuner, sp.framework_resolved).run()
        except (ValueError, NotImplementedError) as e:
            raise ToolError(str(e)) from None
    fw, lat = sp.framework_resolved, r.latency
    PP = max(1, sp.partition.PP)
    # One request alone: every stage pays its local work and its exposed communication, then the LM head.
    local = lat.t_prefill_local
    comm_exposed = max(0.0, lat.t_prefill_comm - fw.comm_overlap_factor * local)
    stage = local + comm_exposed
    parts = {"stages_local": PP * local, "communication_exposed": PP * comm_exposed,
             "lm_head": lat.t_prefill - PP * stage}
    kind = "compute" if lat.t_prefill_compute_eff >= lat.t_prefill_mem else "memory"

    n_rep = N_replica(sp.partition, fw)
    dp = replicas_in_system(sp.system, n_rep, stages=PP)
    B, S = sp.tuner.B_prefill, sp.tuner.S_input
    tokens_per_s = B * S / lat.t_prefill_batched if lat.t_prefill_batched > 0 else float("inf")
    out = {
        "headline": {
            "prefill_ms": ms(lat.t_prefill),
            "prefill_batched_ms": ms(lat.t_prefill_batched),
            "prefill_chunked_ms": ms(lat.t_prefill_chunked) if sp.tuner.chunk_size > 0 else None,
            "input_tokens_per_s_per_gpu": tokens_per_s / n_rep,
            "input_tokens_per_s_total": dp * tokens_per_s,
            "requests_per_s_per_replica": tokens_per_s / S if S > 0 else None,
            "bound_by": _bound_by(parts, kind),
        },
        "step_ms": {"total": ms(lat.t_prefill), **{k: ms(v) for k, v in parts.items()}, "roofline_kind": kind,
                    "per_stage_compute": ms(lat.t_prefill_compute_eff), "per_stage_memory": ms(lat.t_prefill_mem),
                    "per_stage_communication": ms(lat.t_prefill_comm),
                    "per_stage_kernel_launch_budget": ms(lat.t_kernel_per_stage)},
        "chunks": lat.n_chunks if sp.tuner.chunk_size > 0 else None,
        "partition": {"PP": sp.partition.PP, "TP": sp.partition.TP, "EP": sp.partition.EP, "SP": sp.partition.SP,
                      "devices_per_replica": n_rep, "replicas": dp, "num_devices": sp.system.num_devices,
                      "attention_mode": fw.attention_mode, "tp_ep_layout": fw.tp_ep_layout,
                      "prompt": S, "batch": B, "chunk_size": sp.tuner.chunk_size},
        "algorithms": {f.name: getattr(fw, f.name) for f in fields(fw) if "algorithm" in f.name},
        "warnings": _warnings(base, caught),
        "provenance": _provenance(args, base),
    }
    return _finish_json(out)


# ── sweep ──────────────────────────────────────────────────────────────────────────────────────────────────

def _frontier(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Points no other point beats on both tokens per second per user and per GPU, by per-user speed."""
    best_gpu = float("-inf")
    out = []
    for p in sorted(points, key=lambda p: (-p["per_user"], -p["per_gpu"])):
        if p["per_gpu"] > best_gpu:
            out.append(p)
            best_gpu = p["per_gpu"]
    return sorted(out, key=lambda p: p["per_user"])


def _thin(rows: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    if len(rows) <= n:
        return rows
    if n == 1:
        return [rows[-1]]
    idx = sorted({round(i * (len(rows) - 1) / (n - 1)) for i in range(n)})
    return [rows[i] for i in idx]


def _row(p: dict[str, Any]) -> dict[str, Any]:
    part = p["partition"]
    return {"PP": part.PP, "TP": part.TP, "EP": part.EP, "SP": part.SP, "batch": p["batch"],
            "devices_per_replica": p["n_rep"], "replicas": p["dp"], **_headline(p)}


def sweep(args: dict[str, Any]) -> dict[str, Any]:
    with warnings.catch_warnings(record=True) as caught0:
        warnings.simplefilter("always")
        try:
            base = base_specs(args)
        except (ValueError, NotImplementedError) as e:
            raise ToolError(str(e)) from None
    batches = sorted(set(args.get("batches") or DEFAULT_BATCHES))
    kw = {"framework": base.framework}
    if "pp_max" in args:
        kw["pp_max"] = int(args["pp_max"])
    partitions = enumerate_partitions(base.model, base.system, **kw)
    n_runs = len(partitions) * len(batches)
    if n_runs > MAX_SWEEP_RUNS:
        raise ToolError(f"{n_runs} runs ({len(partitions)} partitions x {len(batches)} batches) is above the "
                        f"limit of {MAX_SWEEP_RUNS}; give fewer batches or a smaller pp_max")
    include_unfit = bool(args.get("include_unfit", False))

    points, failures, unfit = [], Counter(), 0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for part in partitions:
            for B in batches:
                try:
                    sp = finish(base, part, decode_tuner(args["context"], B, args.get("speculative")))
                    calc, r = _run_decode(sp)
                except (ValueError, NotImplementedError) as e:
                    failures[str(e)] += 1
                    continue
                n = _decode_numbers(sp, calc, r)
                if not n["fits"]:
                    unfit += 1
                    if not include_unfit:
                        continue
                points.append({**n, "partition": part, "batch": B})
    if not points:
        why = f"; the first failure: {failures.most_common(1)[0][0]}" if failures else ""
        raise ToolError(f"no configuration to report: {n_runs} runs, {unfit} did not fit in memory, "
                        f"{sum(failures.values())} failed{why}")

    frontier = _frontier(points)
    best = None
    target = args.get("tpot_target_ms")
    if target is not None:
        meeting = [p for p in points if ms(p["TPOT"]) <= target]
        if meeting:
            best = _row(max(meeting, key=lambda p: (p["per_gpu"], p["per_user"])))
    max_rows = int(args.get("max_rows", 60))
    rows = [_row(p) for p in _thin(frontier, max_rows)]
    out = {
        "frontier": rows,
        "frontier_size": len(frontier),
        "truncated": len(rows) < len(frontier),
        "target_TPOT_ms": target,
        "best_under_target": best,
        "counts": {"partitions": len(partitions), "batches": len(batches), "runs": n_runs,
                   "reported": len(points), "did_not_fit": unfit, "failed": sum(failures.values())},
        "failures": [{"message": m, "runs": c} for m, c in failures.most_common(5)],
        "batches": batches,
        "context": int(args["context"]),
        "warnings": _warnings(base, [*caught0, *caught]),
        "provenance": _provenance(args, base),
    }
    return _finish_json(out)


# ── e2e ────────────────────────────────────────────────────────────────────────────────────────────────────

# The handoff settings of scripts/e2e_demo.py, which calls them MoonCake-class: a 5 us link start-up, one RDMA
# write request per layer and shard at 1 us each, and a repack factor of 1.2 when a repack rate is given.
E2E_LINK_LATENCY_US = 5.0
E2E_TAU_WR_US = 1.0
E2E_REPACK_ETA = 1.2


def _disagg(args: dict[str, Any], model, part) -> DisaggSpec:
    if args.get("deployment", "co_located") == "co_located":
        return DisaggSpec(disaggregated=False)
    if not args.get("link_GBps"):
        raise ToolError("a disaggregated deployment needs link_GBps, the delivered rate of the link that carries "
                        "the cache from the prefill devices to the decode devices")
    repack = float(args.get("repack_GBps", 0.0))
    return DisaggSpec(disaggregated=True, inter_alpha_us=float(args.get("link_latency_us", E2E_LINK_LATENCY_US)),
                      inter_bandwidth_GBps=float(args["link_GBps"]), N_WR=model.L * part.TP * part.SP,
                      tau_WR_us=E2E_TAU_WR_US, overlap_rho_KV=float(args.get("kv_overlap", 0.0)),
                      repack_GBps=repack, repack_eta=E2E_REPACK_ETA if repack > 0 else 1.0)


def e2e(args: dict[str, Any]) -> dict[str, Any]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            base = base_specs(args)
            prompt, out_tok = int(args["prompt"]), int(args.get("output_tokens", 1024))
            context = int(args.get("context", prompt + out_tok // 2))
            tuner = TuningSpec(S_decode=context, B_decode=int(args["batch"]), S_input=prompt, B_prefill=1,
                               chunk_size=int(args.get("chunk_size", 0)))
            part = partition_of(args.get("partition"))
            sp = finish(base, part, tuner)
            fw = sp.framework_resolved
            dec = InferenceCalculator(sp.model, sp.system, part, tuner, fw).run()
            pre = PrefillCalculator(sp.model, sp.system, part, tuner, fw).run()
            disagg = _disagg(args, sp.model, part)
            r = E2ECalculator(dec, pre, OverheadSpec(), disagg, sp.model, sp.system, part, tuner,
                              framework=fw, prefill_framework=fw).run()
        except (ValueError, NotImplementedError) as e:
            raise ToolError(str(e)) from None
    t_prefill = pre.latency.t_prefill
    out = {
        "headline": {
            "TTFT_ms": ms(r.TTFT), "TPOT_ms": ms(r.TPOT), "tokens_per_s_per_user": r.interactivity,
            "tokens_per_s_per_gpu": r.throughput_per_gpu, "tokens_per_s_total": r.TTPS,
            "TTFT_chunked_ms": ms(r.TTFT_chunked) if tuner.chunk_size > 0 else None,
        },
        "ttft_ms": {"scheduling": ms(r.t_sched), "prefill": ms(t_prefill), "handoff": ms(r.t_handoff),
                    "of_which_repack": ms(r.t_repack),
                    "first_token_after_prefill": ms(r.TTFT - r.t_sched - t_prefill - r.t_handoff),
                    "second_token": ms(r.t_second_token)},
        "handoff": {"deployment": args.get("deployment", "co_located"), "streams": r.handoff_streams,
                    "rate_GBps": r.handoff_rate_GBps, "bottleneck": r.handoff_bottleneck},
        "kv_cache_GB_total": gb(r.M_KV_total),
        "workload": {"prompt": prompt, "output_tokens": out_tok, "decode_context": context,
                     "batch_per_replica": tuner.B_decode, "chunk_size": tuner.chunk_size},
        "partition": {"PP": part.PP, "TP": part.TP, "EP": part.EP, "SP": part.SP,
                      "attention_mode": fw.attention_mode, "tp_ep_layout": fw.tp_ep_layout,
                      "num_devices": sp.system.num_devices},
        "warnings": _warnings(base, caught),
        "provenance": _provenance(args, base),
    }
    return _finish_json(out)


# ── the tool table ─────────────────────────────────────────────────────────────────────────────────────────

TOOLS: list[Tool] = [
    Tool("catalog", "List models, systems, stacks and calibrations",
         "The models, systems and serving stacks (frameworks) in FLARE's database, and the calibration presets "
         "(setups whose constants were fitted to measured TPOT), one row each with its main figures. Start here: "
         "the other tools take these ids.",
         schemas.CATALOG["input"], schemas.CATALOG["output"], catalog),
    Tool("describe", "Show one database entry",
         "The stored JSON of one model, system, framework or calibration preset, for the figures the catalog row "
         "leaves out.",
         schemas.DESCRIBE["input"], schemas.DESCRIBE["output"], describe),
    Tool("decode", "Decode performance of one configuration",
         "Time per output token (TPOT), tokens per second per user, per GPU and in total, memory per device, and "
         "where the step time goes, for one model on one system at one partition, batch and context length; "
         "optionally with speculative decoding. An analytical estimate from FLARE's model, not a measurement: "
         "the 'default' framework is a neutral roofline with no host overhead, so it is optimistic.",
         schemas.DECODE["input"], schemas.DECODE["output"], decode),
    Tool("prefill", "Prefill performance of one configuration",
         "Prefill time of one prompt alone, of a batch of prompts together and, with a chunk size, of one prompt "
         "in chunks; input tokens per second per GPU and in total; and where the time goes. This is the "
         "hardware time of the prefill: time to first token also includes queueing and, when prefill and "
         "decode run on separate devices, the cache handoff, which this tool does not price.",
         schemas.PREFILL["input"], schemas.PREFILL["output"], prefill),
    Tool("sweep", "Best decode configurations for a model on a system",
         "Runs decode for every valid partition of the system and every batch in a list, and returns the "
         "frontier of tokens per second per user against tokens per second per GPU (the configurations no "
         "other one beats on both), plus the best configuration under a TPOT target when one is given. Returns "
         "rows, not a plot; a few thousand runs take well under a second.",
         schemas.SWEEP["input"], schemas.SWEEP["output"], sweep),
    Tool("e2e", "End-to-end latency of one request",
         "Time to first token (TTFT), split into scheduling, prefill, the cache handoff and the first decode step; "
         "TPOT; and throughput, for one configuration, co-located (prefill and decode on the same devices) or "
         "disaggregated (prefill and decode on separate devices joined by a link of the given rate). Prefill and "
         "decode use the same system and partition; queueing under load, prefix reuse and separate prefill "
         "hardware are not in this tool yet.",
         schemas.E2E["input"], schemas.E2E["output"], e2e),
]

_BY_NAME = {t.name: t for t in TOOLS}


def call_tool(name: str, args: dict[str, Any]) -> ToolResult:
    tool = _BY_NAME.get(name)
    if tool is None:
        raise ToolError(f"no tool {name!r}; the tools are {[t.name for t in TOOLS]}")
    structured = tool.handler(args)
    return ToolResult(structured, json.dumps(structured, separators=(",", ":")))
