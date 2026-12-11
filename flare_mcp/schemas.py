"""The tools' input and output JSON Schemas (2020-12), written out rather than generated from type hints.

Id lists and the framework override fields are read from the library when this module is imported, so the schema
a client sees names every valid id and every overridable field.
"""

from __future__ import annotations

from typing import Any

from .resolve import FRAMEWORK_OVERRIDES, KINDS, SPEC_METHODS, ids

__all__ = ["CATALOG", "DESCRIBE", "DECODE", "PREFILL", "SWEEP", "E2E", "ANNOTATIONS"]

# Every tool reads the bundled database and computes: nothing is written, nothing outside is reached.
ANNOTATIONS = {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False}

_KIND = {"type": "string", "enum": sorted(KINDS)}
_OBJ = {"type": "object"}
_LIST_OF_OBJ = {"type": "array", "items": {"type": "object"}}
_PROVENANCE = {
    "type": "object",
    "properties": {
        "estimate": {"type": "string"},
        "library_commit": {"type": "string"},
        "calibration": {"type": "string"},
    },
    "required": ["estimate", "library_commit", "calibration"],
}


def _id_of(kind: str, description: str) -> dict[str, Any]:
    return {"type": "string", "enum": ids(kind), "description": description}


CATALOG = {
    "input": {
        "type": "object",
        "properties": {"kind": {**_KIND, "description": "Only this kind; every kind when left out."}},
        "additionalProperties": False,
    },
    "output": {
        "type": "object",
        "properties": {"models": _LIST_OF_OBJ, "systems": _LIST_OF_OBJ, "frameworks": _LIST_OF_OBJ,
                       "calibrations": _LIST_OF_OBJ},
    },
}

DESCRIBE = {
    "input": {
        "type": "object",
        "properties": {"kind": _KIND, "id": {"type": "string", "description": "An id the catalog tool lists."}},
        "required": ["kind", "id"],
        "additionalProperties": False,
    },
    "output": {
        "type": "object",
        "properties": {"kind": {"type": "string"}, "id": {"type": "string"}, "spec": _OBJ},
        "required": ["kind", "id", "spec"],
    },
}

_PARTITION = {
    "type": "object",
    "description": "Shard factors; each defaults to 1. Data parallelism is not given: it is the number of whole "
                   "replicas the system holds.",
    "properties": {
        "PP": {"type": "integer", "minimum": 1, "description": "pipeline stages"},
        "TP": {"type": "integer", "minimum": 1, "description": "tensor parallelism"},
        "EP": {"type": "integer", "minimum": 1, "description": "expert parallelism"},
        "SP": {"type": "integer", "minimum": 1, "description": "sequence (context) parallelism"},
    },
    "additionalProperties": False,
}

_SPECULATIVE = {
    "type": "object",
    "description": "Speculative decoding. Leave out for plain decoding. Give one acceptance rate (p_accept) or "
                   "one per draft depth (accept_rates; a shorter list repeats its last rate).",
    "properties": {
        "method": {"type": "string", "enum": list(SPEC_METHODS)},
        "n_draft": {"type": "integer", "minimum": 1, "description": "draft tokens per step"},
        "p_accept": {"type": "number", "minimum": 0, "maximum": 1},
        "accept_rates": {"type": "array", "items": {"type": "number", "minimum": 0, "maximum": 1}, "minItems": 1},
        "verify_tokens": {"type": "integer", "minimum": 2, "description": "tokens verified per sequence, for a "
                          "tree; default n_draft + 1"},
        "draft_layers": {"type": "number", "minimum": 0, "description": "model-equivalent layers per draft pass "
                         "(overrides the method's preset)"},
        "draft_head": {"type": "number", "minimum": 0, "description": "output-head passes per drafted token "
                       "(overrides the method's preset)"},
    },
    "required": ["method", "n_draft"],
    "additionalProperties": False,
}

_OVERRIDES = {
    "type": "object",
    "description": "Calibration and stack settings. flops_eta and bw_eta scale the device's compute peak and "
                   "memory bandwidth; framework sets fields of the framework spec (see describe kind=framework).",
    "properties": {
        "flops_eta": {"type": "number", "exclusiveMinimum": 0, "maximum": 1},
        "bw_eta": {"type": "number", "exclusiveMinimum": 0, "maximum": 1},
        "framework": {"type": "object", "properties": FRAMEWORK_OVERRIDES, "additionalProperties": False},
    },
    "additionalProperties": False,
}

_CALIBRATION = {
    "type": "string", "enum": ids("calibration"),
    "description": "A calibration preset (catalog kind=calibration): the constants a validator fitted so that "
                   "predicted TPOT matches measured TPOT for one model, system and serving stack. It must match "
                   "the model and system; it sets the stack, so leave framework out. The layout defaults to the "
                   "first one the preset was checked on; set overrides.framework.attention_mode / tp_ep_layout to "
                   "choose another.",
}

_STEP = {
    "type": "object",
    "properties": {
        "total": {"type": ["number", "null"]},
        "roofline": {"type": ["number", "null"]},
        "roofline_kind": {"type": "string", "enum": ["compute", "memory"]},
        "communication_exposed": {"type": ["number", "null"]},
        "kernel_launch_exposed": {"type": ["number", "null"]},
        "lm_head": {"type": ["number", "null"]},
        "host_exposed": {"type": ["number", "null"]},
    },
}

DECODE = {
    "input": {
        "type": "object",
        "properties": {
            "model": _id_of("model", "Model id (catalog kind=model)."),
            "system": _id_of("system", "System id (catalog kind=system)."),
            "framework": {**_id_of("framework", "Serving-stack id (catalog kind=framework). 'default' is a "
                                   "neutral roofline with no host or launch overhead."), "default": "default"},
            "partition": _PARTITION,
            "batch": {"type": "integer", "minimum": 1, "description": "Sequences decoded together per replica."},
            "context": {"type": "integer", "minimum": 1,
                        "description": "Tokens of context each sequence holds (prompt plus generated so far)."},
            "num_devices": {"type": "integer", "minimum": 1,
                            "description": "Devices in the system. A multi-box system is resized to this count."},
            "speculative": _SPECULATIVE,
            "overrides": _OVERRIDES,
            "calibration": _CALIBRATION,
        },
        "required": ["model", "system", "batch", "context"],
        "additionalProperties": False,
    },
    "output": {
        "type": "object",
        "properties": {
            "headline": {
                "type": "object",
                "properties": {
                    "TPOT_ms": {"type": ["number", "null"]},
                    "tokens_per_s_per_user": {"type": ["number", "null"]},
                    "tokens_per_s_per_gpu": {"type": ["number", "null"]},
                    "tokens_per_s_total": {"type": ["number", "null"]},
                    "fits_in_memory": {"type": "boolean"},
                    "bound_by": {"type": "string"},
                },
                "required": ["TPOT_ms", "tokens_per_s_per_user", "tokens_per_s_per_gpu", "tokens_per_s_total",
                             "fits_in_memory", "bound_by"],
            },
            "step_ms": _STEP,
            "speculative": {"type": ["object", "null"]},
            "memory_GB_per_device": _OBJ,
            "partition": _OBJ,
            "algorithms": _OBJ,
            "warnings": {"type": "array", "items": {"type": "string"}},
            "nulls": _OBJ,
            "provenance": _PROVENANCE,
        },
        "required": ["headline", "step_ms", "speculative", "memory_GB_per_device", "partition", "algorithms",
                     "warnings", "nulls", "provenance"],
    },
}

_COMMON_RUN = {
    "model": _id_of("model", "Model id (catalog kind=model)."),
    "system": _id_of("system", "System id (catalog kind=system)."),
    "framework": {**_id_of("framework", "Serving-stack id (catalog kind=framework). 'default' is a neutral "
                           "roofline with no host or launch overhead."), "default": "default"},
    "num_devices": {"type": "integer", "minimum": 1,
                    "description": "Devices in the system. A multi-box system is resized to this count."},
    "overrides": _OVERRIDES,
    "calibration": _CALIBRATION,
}
_NUM = {"type": ["number", "null"]}

PREFILL = {
    "input": {
        "type": "object",
        "properties": {
            **_COMMON_RUN,
            "partition": _PARTITION,
            "prompt": {"type": "integer", "minimum": 1, "description": "Prompt tokens per request."},
            "batch": {"type": "integer", "minimum": 1, "default": 1,
                      "description": "Requests prefilled together per replica."},
            "chunk_size": {"type": "integer", "minimum": 0, "default": 0,
                           "description": "Chunked prefill: tokens per chunk; 0 is no chunking."},
        },
        "required": ["model", "system", "prompt"],
        "additionalProperties": False,
    },
    "output": {
        "type": "object",
        "properties": {
            "headline": {
                "type": "object",
                "properties": {"prefill_ms": _NUM, "prefill_batched_ms": _NUM, "prefill_chunked_ms": _NUM,
                               "input_tokens_per_s_per_gpu": _NUM, "input_tokens_per_s_total": _NUM,
                               "requests_per_s_per_replica": _NUM, "bound_by": {"type": "string"}},
                "required": ["prefill_ms", "prefill_batched_ms", "prefill_chunked_ms",
                             "input_tokens_per_s_per_gpu", "input_tokens_per_s_total", "bound_by"],
            },
            "step_ms": _OBJ,
            "chunks": {"type": ["integer", "null"]},
            "partition": _OBJ,
            "algorithms": _OBJ,
            "warnings": {"type": "array", "items": {"type": "string"}},
            "nulls": _OBJ,
            "provenance": _PROVENANCE,
        },
        "required": ["headline", "step_ms", "partition", "algorithms", "warnings", "nulls", "provenance"],
    },
}

_SWEEP_ROW = {
    "type": "object",
    "properties": {
        "PP": {"type": "integer"}, "TP": {"type": "integer"}, "EP": {"type": "integer"}, "SP": {"type": "integer"},
        "batch": {"type": "integer"}, "devices_per_replica": {"type": "integer"}, "replicas": {"type": "integer"},
        "TPOT_ms": _NUM, "tokens_per_s_per_user": _NUM, "tokens_per_s_per_gpu": _NUM, "tokens_per_s_total": _NUM,
        "fits_in_memory": {"type": "boolean"}, "bound_by": {"type": "string"},
    },
    "required": ["PP", "TP", "EP", "SP", "batch", "TPOT_ms", "tokens_per_s_per_user", "tokens_per_s_per_gpu"],
}

SWEEP = {
    "input": {
        "type": "object",
        "properties": {
            **_COMMON_RUN,
            "context": {"type": "integer", "minimum": 1,
                        "description": "Tokens of context each sequence holds (prompt plus generated so far)."},
            "batches": {"type": "array", "items": {"type": "integer", "minimum": 1}, "minItems": 1, "maxItems": 64,
                        "description": "Batches per replica to try; default 1, 2, 4, ... 512."},
            "pp_max": {"type": "integer", "minimum": 1, "description": "Largest pipeline depth to try."},
            "tpot_target_ms": {"type": "number", "exclusiveMinimum": 0,
                               "description": "Also return the configuration with the most tokens per second per "
                                              "GPU whose TPOT is at or under this."},
            "include_unfit": {"type": "boolean", "default": False,
                              "description": "Keep configurations that do not fit in memory."},
            "max_rows": {"type": "integer", "minimum": 1, "maximum": 500, "default": 60,
                         "description": "Most frontier rows returned; a longer frontier is thinned evenly."},
            "speculative": _SPECULATIVE,
        },
        "required": ["model", "system", "context"],
        "additionalProperties": False,
    },
    "output": {
        "type": "object",
        "properties": {
            "frontier": {"type": "array", "items": _SWEEP_ROW},
            "frontier_size": {"type": "integer"},
            "truncated": {"type": "boolean"},
            "target_TPOT_ms": _NUM,
            "best_under_target": {"anyOf": [_SWEEP_ROW, {"type": "null"}]},
            "counts": _OBJ,
            "failures": _LIST_OF_OBJ,
            "batches": {"type": "array", "items": {"type": "integer"}},
            "context": {"type": "integer"},
            "warnings": {"type": "array", "items": {"type": "string"}},
            "nulls": _OBJ,
            "provenance": _PROVENANCE,
        },
        "required": ["frontier", "frontier_size", "truncated", "target_TPOT_ms", "best_under_target", "counts",
                     "failures", "warnings", "nulls", "provenance"],
    },
}

E2E = {
    "input": {
        "type": "object",
        "properties": {
            **_COMMON_RUN,
            "partition": _PARTITION,
            "batch": {"type": "integer", "minimum": 1, "description": "Sequences decoded together per replica."},
            "prompt": {"type": "integer", "minimum": 1, "description": "Prompt tokens of the request."},
            "output_tokens": {"type": "integer", "minimum": 1, "default": 1024,
                              "description": "Tokens generated per request; sets the default decode context."},
            "context": {"type": "integer", "minimum": 1,
                        "description": "Decode context per sequence; default prompt + output_tokens / 2, the "
                                       "average over the answer."},
            "chunk_size": {"type": "integer", "minimum": 0, "default": 0,
                           "description": "Chunked prefill: tokens per chunk; 0 is no chunking."},
            "deployment": {"type": "string", "enum": ["co_located", "disaggregated"], "default": "co_located"},
            "link_GBps": {"type": "number", "exclusiveMinimum": 0,
                          "description": "Disaggregated: delivered rate of the prefill-to-decode link, GB/s."},
            "link_latency_us": {"type": "number", "minimum": 0, "default": 5.0,
                                "description": "Disaggregated: start-up latency of the link, microseconds."},
            "kv_overlap": {"type": "number", "minimum": 0, "maximum": 1, "default": 0.0,
                           "description": "Disaggregated: share of the prefill time the cache transfer can "
                                          "overlap (layer-by-layer streaming)."},
            "repack_GBps": {"type": "number", "minimum": 0, "default": 0.0,
                            "description": "Disaggregated: decode-side rate for re-laying out the cache when the "
                                           "partitions differ; 0 is no repack."},
        },
        "required": ["model", "system", "batch", "prompt"],
        "additionalProperties": False,
    },
    "output": {
        "type": "object",
        "properties": {
            "headline": {
                "type": "object",
                "properties": {"TTFT_ms": _NUM, "TPOT_ms": _NUM, "tokens_per_s_per_user": _NUM,
                               "tokens_per_s_per_gpu": _NUM, "tokens_per_s_total": _NUM, "TTFT_chunked_ms": _NUM},
                "required": ["TTFT_ms", "TPOT_ms", "tokens_per_s_per_user", "tokens_per_s_per_gpu",
                             "tokens_per_s_total"],
            },
            "ttft_ms": _OBJ,
            "handoff": _OBJ,
            "kv_cache_GB_total": _NUM,
            "workload": _OBJ,
            "partition": _OBJ,
            "warnings": {"type": "array", "items": {"type": "string"}},
            "nulls": _OBJ,
            "provenance": _PROVENANCE,
        },
        "required": ["headline", "ttft_ms", "handoff", "workload", "partition", "warnings", "nulls", "provenance"],
    },
}
