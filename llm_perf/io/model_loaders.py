# llm_perf/io/model_loaders.py

import json
from pathlib import Path
from typing import Any, Dict, Optional

from ..specs.model_spec import LlmModelSpec, MLASpec, MoESpec
from ..utils import validate_positive_int_fields


def _load_json(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _parse_moe(moe_cfg: Optional[Dict[str, Any]]) -> Optional[MoESpec]:
    if moe_cfg is None:
        return None

    # Basic sanity checks for MoE fields: all must be integers > 1
    validate_positive_int_fields(
        moe_cfg,
        ["n_experts", "k_active", "I_moe"],
        prefix="MoE configuration",
    )

    if "n_moe_layers" in moe_cfg and moe_cfg["n_moe_layers"] is not None:
        validate_positive_int_fields(
            moe_cfg,
            ["n_moe_layers"],
            prefix="MoE configuration",
        )

    return MoESpec(
        n_experts=int(moe_cfg["n_experts"]),
        k_active=int(moe_cfg["k_active"]),
        I_moe=int(moe_cfg["I_moe"]),
        n_moe_layers=int(moe_cfg["n_moe_layers"])
        if "n_moe_layers" in moe_cfg and moe_cfg["n_moe_layers"] is not None
        else None,
        expert_reuse_share=float(moe_cfg.get("expert_reuse_share", 0.0)),
        I_shared=int(moe_cfg["I_shared"]) if moe_cfg.get("I_shared") is not None else None,
        n_shared_experts=int(moe_cfg.get("n_shared_experts", 0)),
        expert_bytes_per_param=float(moe_cfg["expert_bytes_per_param"])
        if moe_cfg.get("expert_bytes_per_param") is not None
        else None,
    )


def _parse_mla(mla_cfg: Optional[Dict[str, Any]]) -> Optional[MLASpec]:
    if mla_cfg is None:
        return None

    validate_positive_int_fields(
        mla_cfg,
        ["d_c", "d_q_c", "d_qk_nope", "d_qk_rope", "d_v"],
        prefix="MLA configuration",
    )

    return MLASpec(
        d_c=int(mla_cfg["d_c"]),
        d_q_c=int(mla_cfg["d_q_c"]),
        d_qk_nope=int(mla_cfg["d_qk_nope"]),
        d_qk_rope=int(mla_cfg["d_qk_rope"]),
        d_v=int(mla_cfg["d_v"]),
    )


def model_spec_from_json_dict(cfg: Dict[str, Any]) -> LlmModelSpec:
    """
    Build LlmModelSpec from a config dict.

    Expected format:

        {
          "schema": "llm_perf.model",
          "name": "...",
          "L": 32,
          "H": 4096,
          "n_q": 32,
          "n_kv": 8,
          "I_dense": 14336,
          "vocab_size": 128256,
          "max_seq_len": 8192,
          "bytes_per_param": 2,
          "moe": { ... } | null
        }

    If 'schema' is missing, we still try to parse using the same keys.
    """
    schema = cfg.get("schema", "llm_perf.model")
    if not schema.startswith("llm_perf.model"):
        # Future: support HF configs or other schemas
        raise ValueError(f"Unsupported model schema: {schema}")

    validate_positive_int_fields(
        cfg,
        [
            "L",
            "H",
            "n_q",
            "n_kv",
            "vocab_size",
            "max_seq_len",
        ],
        prefix="model configuration",
    )
    from ..utils.data_check import (
        validate_nonnegative_int_fields,
        validate_positive_float_fields,
    )
    validate_nonnegative_int_fields(
        cfg,
        ["I_dense"],
        prefix="model configuration",
    )
    validate_positive_float_fields(
        cfg,
        ["bytes_per_param"],
        prefix="model configuration",
    )

    moe = _parse_moe(cfg.get("moe"))
    mla = _parse_mla(cfg.get("mla"))

    return LlmModelSpec(
        name=str(cfg.get("name", "unnamed_model")),
        L=int(cfg["L"]),
        H=int(cfg["H"]),
        n_q=int(cfg["n_q"]),
        n_kv=int(cfg["n_kv"]),
        I_dense=int(cfg["I_dense"]),
        vocab_size=int(cfg["vocab_size"]),
        max_seq_len=int(cfg["max_seq_len"]),
        bytes_per_param=float(cfg["bytes_per_param"]),
        moe=moe,
        mla=mla,
        kv_bytes_per_elem=_optional_positive_float(cfg, "kv_bytes_per_elem"),
        act_bytes_per_elem=_optional_positive_float(cfg, "act_bytes_per_elem"),
        head_dim=int(cfg["head_dim"]) if cfg.get("head_dim") is not None else None,
        tied_embeddings=bool(cfg.get("tied_embeddings", True)),
        attn_params_per_layer=_optional_positive_float(cfg, "attn_params_per_layer"),
        attn_score_width=_optional_positive_float(cfg, "attn_score_width"),
        kv_elems_per_token_per_layer=_optional_positive_float(cfg, "kv_elems_per_token_per_layer"),
        kv_head_split=bool(cfg.get("kv_head_split", True)),
        attn_window=_window(cfg)[0],
        n_window_layers=_window(cfg)[1],
    )


def _window(cfg):
    """(attn_window, n_window_layers) of a model JSON; (None, 0) when it has no sliding-window layers."""
    w, n = cfg.get("attn_window"), int(cfg.get("n_window_layers", 0) or 0)
    if w is None and n == 0:
        return None, 0
    if w is None or int(w) < 1 or n < 1 or n > int(cfg["L"]):
        raise ValueError(
            f"attn_window and n_window_layers go together: a window of at least 1 token on 1..L layers "
            f"(got attn_window={w!r}, n_window_layers={n!r}, L={cfg['L']})")
    return int(w), n


def _optional_positive_float(cfg: Dict[str, Any], key: str) -> Optional[float]:
    """Read an optional positive float; absent or null means "not set"."""
    v = cfg.get(key)
    if v is None:
        return None
    v = float(v)
    if v <= 0:
        raise ValueError(f"model configuration: '{key}' must be positive, got {v!r}")
    return v


def load_model_spec(path: str | Path) -> LlmModelSpec:
    """
    Load LlmModelSpec from a JSON file.

    Example:
        model = load_model_spec("model.json")
    """
    cfg = _load_json(path)
    return model_spec_from_json_dict(cfg)
