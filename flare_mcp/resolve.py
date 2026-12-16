"""Turn tool arguments into the library's specs.

Ids are checked against the database's own id lists, and a file path is never accepted. Overrides are limited to
the framework spec's fields (the whitelist is built from its dataclass fields when the module is imported) and
two system deflators; the model and the hardware are changed only by adding a database entry.

A calibration preset is one setup the validators fitted (benchmark/validate/calibration.json, plus
calibration_local.json when present): its framework is built the way the validators build theirs (the neutral
framework with the preset's fields, in-network collectives off), its system carries the preset's bandwidth and
compute factors, and its model the preset's precision, so a preset run gives the validated numbers.
"""

from __future__ import annotations

import dataclasses
import json
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import llm_perf
from llm_perf.core.collective_algo_opt import optimize_collective_algorithms
from llm_perf.io import (
    list_framework_ids,
    list_hw_system_ids,
    list_model_ids,
    load_framework_from_db,
    load_model_from_db,
    load_system_from_db,
    system_with_eta,
)
from llm_perf.specs.framework_spec import FrameworkSpec
from llm_perf.specs.partition_spec import PartitionSpec
from llm_perf.specs.tuner_spec import TuningSpec

__all__ = [
    "ToolError", "KINDS", "ids", "load", "db_path", "FRAMEWORK_OVERRIDES", "SPEC_METHODS",
    "BaseSpecs", "RunSpecs", "base_specs", "partition_of", "decode_tuner", "prefill_tuner", "finish",
    "decode_specs", "library_commit", "calibration_presets", "CALIBRATION_FILES",
]

_DB_ROOT = Path(llm_perf.__file__).resolve().parent / "database"
REPO_ROOT = Path(llm_perf.__file__).resolve().parent.parent


class ToolError(Exception):
    """A refusal the caller can act on: the message says what was wrong and how to put it right."""


CALIBRATION_FILES = (
    REPO_ROOT / "benchmark" / "validate" / "calibration.json",          # published setups
    REPO_ROOT / "benchmark" / "validate" / "calibration_local.json",    # setups kept locally; may be absent
)


@lru_cache(maxsize=1)
def _calibration_files() -> tuple[dict[str, dict], str]:
    presets: dict[str, dict] = {}
    source = ""
    for path in CALIBRATION_FILES:
        if path.exists():
            doc = json.loads(path.read_text(encoding="utf-8"))
            presets.update(doc["presets"])
            source = source or doc.get("source", "")
    return presets, source


def calibration_presets() -> dict[str, dict]:
    return dict(_calibration_files()[0])


# kind -> (id lister, loader, database folder; None for the calibration presets, which share two files)
KINDS = {
    "model": (list_model_ids, load_model_from_db, "model"),
    "system": (list_hw_system_ids, load_system_from_db, "system"),
    "framework": (list_framework_ids, load_framework_from_db, "framework"),
    "calibration": (lambda: sorted(calibration_presets()), lambda i: calibration_presets()[i], None),
}

SPEC_METHODS = ("mtp", "eagle", "medusa", "ngram")


def ids(kind: str) -> list[str]:
    return list(KINDS[kind][0]())


def _check(kind: str, id_: str) -> None:
    known = ids(kind)
    if id_ not in known:
        raise ToolError(f"unknown {kind} {id_!r}; the {kind}s are {known} (see the catalog tool)")


def load(kind: str, id_: str):
    _check(kind, id_)
    return KINDS[kind][1](id_)


def db_path(kind: str, id_: str) -> Path:
    _check(kind, id_)
    if KINDS[kind][2] is None:
        raise ToolError(f"{kind} entries are not stored one per file")
    return _DB_ROOT / KINDS[kind][2] / f"{id_}.json"


# ── framework overrides: one JSON type per dataclass field ─────────────────────────────────────────────────

_JSON_TYPES = {
    bool: "boolean",
    int: "integer",
    float: "number",
    str: "string",
    Optional[float]: ["number", "null"],
    Optional[int]: ["integer", "null"],
}


def _override_schemas() -> dict[str, dict[str, Any]]:
    out = {}
    for f in dataclasses.fields(FrameworkSpec):
        t = _JSON_TYPES.get(f.type)
        if t is not None:
            out[f.name] = {"type": t}
    return out


FRAMEWORK_OVERRIDES: dict[str, dict[str, Any]] = _override_schemas()


def _apply_framework_overrides(fw: FrameworkSpec, overrides: dict[str, Any]) -> FrameworkSpec:
    if not overrides:
        return fw
    unknown = sorted(set(overrides) - set(FRAMEWORK_OVERRIDES))
    if unknown:
        raise ToolError(f"unknown framework fields {unknown}; the fields are {sorted(FRAMEWORK_OVERRIDES)}")
    fields = {f.name: f for f in dataclasses.fields(FrameworkSpec)}
    values = {}
    for k, v in overrides.items():
        if v is not None and fields[k].type in (float, Optional[float]):
            v = float(v)
        values[k] = v
    try:
        return dataclasses.replace(fw, **values)
    except (ValueError, TypeError) as e:
        raise ToolError(f"framework overrides: {e}") from None


# ── the decode tool's specs ────────────────────────────────────────────────────────────────────────────────

def _speculative_fields(spec: Optional[dict[str, Any]]) -> dict[str, Any]:
    if not spec:
        return {}
    out = {"spec_method": spec["method"], "n_tok_draft": int(spec["n_draft"])}
    if "p_accept" in spec:
        out["p_accept"] = float(spec["p_accept"])
    if "accept_rates" in spec:
        out["spec_accept_rates"] = tuple(float(x) for x in spec["accept_rates"])
    if "verify_tokens" in spec:
        out["spec_verify_tokens"] = int(spec["verify_tokens"])
    if "draft_layers" in spec:
        out["spec_draft_layers"] = float(spec["draft_layers"])
    if "draft_head" in spec:
        out["spec_draft_head"] = float(spec["draft_head"])
    return out


@dataclasses.dataclass(frozen=True)
class BaseSpecs:
    """What a call fixes before the partition and the batch: the model, the system at its device count and
    deflators, and the framework with its overrides (before the algorithm pass). `notes` are warnings about the
    call itself; `calibration` describes the preset used, if any."""
    model: Any
    system: Any
    framework: FrameworkSpec
    notes: tuple[str, ...] = ()
    calibration: Optional[dict[str, Any]] = None


@dataclasses.dataclass(frozen=True)
class RunSpecs:
    model: Any
    system: Any
    partition: PartitionSpec
    tuner: TuningSpec
    framework_resolved: FrameworkSpec  # after optimize_collective_algorithms


def _preset_specs(args: dict[str, Any], preset_id: str) -> BaseSpecs:
    presets, source = _calibration_files()
    if preset_id not in presets:
        raise ToolError(f"unknown calibration {preset_id!r}; the presets are {sorted(presets)}")
    p = presets[preset_id]
    if args["model"] != p["model"] or args["system"] != p["system"]:
        raise ToolError(f"calibration {preset_id!r} was fitted for model {p['model']!r} on system {p['system']!r}, "
                        f"not {args['model']!r} on {args['system']!r}; leave calibration out, or use a preset of "
                        f"that model and system (catalog kind=calibration)")
    if args.get("framework", "default") != "default":
        raise ToolError(f"calibration {preset_id!r} sets the serving stack itself ({p['stack']}); leave framework out")
    ov = args.get("overrides") or {}
    if "flops_eta" in ov or "bw_eta" in ov:
        raise ToolError(f"calibration {preset_id!r} sets flops_eta and bw_eta; leave them out of overrides")
    notes = []
    if p["status"] != "fitted":
        notes.append(f"calibration {preset_id!r}: {p['fit']}")
    model = load("model", args["model"])
    if p.get("bytes_per_param") is not None:
        # The preset's precision is that of the measured checkpoint, for every weight: the experts too, where the
        # model JSON stores them at their own released width (as the validators do).
        model = model.with_weight_precision(float(p["bytes_per_param"]))
    system = system_with_eta(load("system", args["system"]), num_devices=args.get("num_devices"),
                             flops_eta=float(p["flops_eta"]), bw_eta=float(p["bw_eta"]))
    fov = dict(ov.get("framework") or {})
    layout = dict(p["validated_layouts"][0])
    for k in ("attention_mode", "tp_ep_layout"):
        if k in fov:
            layout[k] = fov.pop(k)
    if layout not in p["validated_layouts"]:
        notes.append(f"layout {layout} is not one this preset was checked on: {p['validated_layouts']}")
    # As the validators build theirs (benchmark/validate/common.py, run_framework).
    try:
        framework = FrameworkSpec(name=f"calibration:{preset_id}", **layout, **p["framework"])
    except (ValueError, TypeError) as e:
        raise ToolError(f"calibration {preset_id!r}: {e}") from None
    if fov:
        notes.append(f"framework overrides {sorted(fov)} change the calibrated setup; its fit does not cover them")
        framework = _apply_framework_overrides(framework, fov)
    detail = {"preset": preset_id, "stack": p["stack"], "status": p["status"], "fit": p["fit"],
              "layout": layout, "validated_layouts": p["validated_layouts"], "source": source}
    return BaseSpecs(model, system, framework, tuple(notes), detail)


def base_specs(args: dict[str, Any]) -> BaseSpecs:
    if args.get("calibration"):
        return _preset_specs(args, args["calibration"])
    model = load("model", args["model"])
    system = load("system", args["system"])
    framework = load("framework", args.get("framework", "default"))
    ov = args.get("overrides") or {}
    num_devices = args.get("num_devices")
    flops_eta = float(ov.get("flops_eta", 1.0))
    bw_eta = float(ov.get("bw_eta", 1.0))
    if num_devices is not None or flops_eta != 1.0 or bw_eta != 1.0:
        system = system_with_eta(system, num_devices=num_devices, flops_eta=flops_eta, bw_eta=bw_eta)
    framework = _apply_framework_overrides(framework, ov.get("framework") or {})
    return BaseSpecs(model, system, framework)


def partition_of(p: Optional[dict[str, Any]]) -> PartitionSpec:
    p = p or {}
    return PartitionSpec(PP=int(p.get("PP", 1)), TP=int(p.get("TP", 1)), EP=int(p.get("EP", 1)),
                         SP=int(p.get("SP", 1)))


def decode_tuner(context: int, batch: int, speculative: Optional[dict[str, Any]]) -> TuningSpec:
    return TuningSpec(S_decode=int(context), B_decode=int(batch), **_speculative_fields(speculative))


def prefill_tuner(prompt: int, batch: int, chunk_size: int) -> TuningSpec:
    return TuningSpec(S_input=int(prompt), B_prefill=int(batch), chunk_size=int(chunk_size))


def finish(base: BaseSpecs, partition: PartitionSpec, tuner: TuningSpec) -> RunSpecs:
    """Resolve the framework's "auto" collective algorithms for this partition and workload. The library's own
    errors (`ValueError`) are left to the caller."""
    resolved = optimize_collective_algorithms(base.model, partition, base.system, tuner, base.framework)
    return RunSpecs(base.model, base.system, partition, tuner, resolved)


def decode_specs(args: dict[str, Any]) -> RunSpecs:
    """The specs of one decode run."""
    base = base_specs(args)
    return finish(base, partition_of(args.get("partition")),
                  decode_tuner(args["context"], args["batch"], args.get("speculative")))


UNKNOWN_COMMIT = "unknown (not a git checkout)"


@lru_cache(maxsize=1)
def library_commit() -> str:
    """The git commit of the library the server runs, with "+changes" when the working tree differs from it, or
    UNKNOWN_COMMIT when the repository root is not a git checkout of its own (a downloaded archive, a copy)."""

    def git(*args: str) -> str:
        r = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=5)
        return r.stdout.strip() if r.returncode == 0 else ""

    try:
        top = git("rev-parse", "--show-toplevel")
        if not top or Path(top).resolve() != REPO_ROOT.resolve():
            return UNKNOWN_COMMIT
        head = git("rev-parse", "--short=12", "HEAD")
        dirty = git("status", "--porcelain", "--untracked-files=no", "--", "llm_perf")
    except (OSError, subprocess.SubprocessError):
        return UNKNOWN_COMMIT
    return (head or UNKNOWN_COMMIT) + ("+changes" if head and dirty else "")
