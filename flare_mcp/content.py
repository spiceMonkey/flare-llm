"""The server's resources and prompts, without the SDK.

Resources: the modeling documents under `documentation/modeling/` (top level, without the book's table of
contents), read-only, so an agent can quote the equation behind a number. They are served only when the environment
variable `FLARE_MCP_DOCS` is `1` and that folder is present (the published repository does not carry it; the
rendered book does), and the server serves stdio only: they reach the local client that started the server and
nothing else. A read is looked up in the list built
at start-up; a URI is never turned into a path.

Prompts: two worked requests a client can offer its user, each a single user message naming the tools to call.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from .resolve import REPO_ROOT, ToolError, calibration_presets, ids

__all__ = ["DOCS_ENV", "DOC_URI_PREFIX", "Doc", "docs_enabled", "list_docs", "read_doc", "PROMPTS", "get_prompt"]

DOCS_ENV = "FLARE_MCP_DOCS"
DOC_URI_PREFIX = "flare://docs/modeling/"
_DOCS_DIR = REPO_ROOT / "documentation" / "modeling"
_SKIP = {"SUMMARY.md"}  # the book's table of contents, not a document


@dataclass(frozen=True)
class Doc:
    uri: str
    name: str
    title: str
    size: int


def docs_enabled() -> bool:
    return os.environ.get(DOCS_ENV) == "1"


def _title(text: str, fallback: str) -> str:
    for line in text.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return fallback


def _doc_files() -> dict[str, "os.PathLike"]:
    if not docs_enabled() or not _DOCS_DIR.is_dir():
        return {}
    return {DOC_URI_PREFIX + p.stem: p for p in sorted(_DOCS_DIR.glob("*.md")) if p.name not in _SKIP}


def list_docs() -> list[Doc]:
    out = []
    for uri, path in _doc_files().items():
        text = path.read_text(encoding="utf-8")
        out.append(Doc(uri, path.stem, _title(text, path.stem), len(text.encode("utf-8"))))
    return out


def read_doc(uri: str) -> str:
    """The text of one listed document; anything not listed is refused (KeyError)."""
    files = _doc_files()
    if uri not in files:
        if not docs_enabled():
            raise KeyError(f"no resource {uri!r}: the modeling documents are served only when {DOCS_ENV}=1")
        raise KeyError(f"no resource {uri!r}; the documents are {sorted(files)}")
    return files[uri].read_text(encoding="utf-8")


# ── prompts ───────────────────────────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class PromptArg:
    name: str
    description: str
    required: bool = True


@dataclass(frozen=True)
class Prompt:
    name: str
    title: str
    description: str
    arguments: tuple[PromptArg, ...]


def _presets_for(model: str, system: str) -> list[str]:
    return sorted(k for k, p in calibration_presets().items() if p["model"] == model and p["system"] == system)


def _check_ids(args: dict[str, str]) -> None:
    for kind in ("model", "system"):
        if args.get(kind) and args[kind] not in ids(kind):
            raise ToolError(f"unknown {kind} {args[kind]!r}; call catalog for the ids")


def _calibration_hint(model: str, system: str) -> str:
    presets = _presets_for(model, system)
    if not presets:
        return ("No calibration preset matches this model and system, so the numbers rest on the stack's starting "
                "constants; say so.")
    return (f"Calibration presets fitted to measured TPOT exist for this model and system: {', '.join(presets)}. "
            f"Run the sweep once with calibration set to each (and framework left out) and once without, and "
            f"report both; say which preset the recommendation rests on and its fit error (catalog "
            f"kind=calibration).")


def _size_deployment(a: dict[str, str]) -> str:
    fw = f" with framework {a['framework']}" if a.get("framework") else ""
    return (
        f"Size a deployment of {a['model']} on {a['system']}{fw} for a time per output token (TPOT) of at most "
        f"{a['tpot_ms']} ms per user at a decode context of {a.get('context') or '4096'} tokens.\n\n"
        f"1. Call sweep with tpot_target_ms={a['tpot_ms']}. Its best_under_target row is the configuration with "
        f"the most tokens per second per GPU inside the target.\n"
        f"2. Call decode on that row's partition and batch to get the step-time breakdown, and say what bounds "
        f"the step (memory, compute, communication or host work).\n"
        f"3. Show the frontier rows on either side of the target, so the cost of tightening or relaxing it is "
        f"visible.\n"
        f"4. {_calibration_hint(a['model'], a['system'])}\n\n"
        f"Every number is an analytical model estimate, not a measurement: say so, and give the configuration "
        f"(partition, batch, context, framework) each number is for."
    )


def _explain_tpot(a: dict[str, str]) -> str:
    part = a.get("partition") or "TP=1"
    return (
        f"Explain where the time per output token (TPOT) of {a['model']} on {a['system']} goes, with partition "
        f"{part}, batch {a['batch']} and decode context {a.get('context') or '4096'}"
        f"{' under framework ' + a['framework'] if a.get('framework') else ''}.\n\n"
        f"1. Call decode. Its step_ms parts add up to TPOT_ms: report each part and its share.\n"
        f"2. Say which part dominates and why, from the memory and partition fields (weights and cache read per "
        f"step, the collectives, host work per sequence).\n"
        f"3. Call decode again at half and at twice the batch and say how TPOT and tokens per second per GPU move.\n"
        f"4. If the server lists resources under {DOC_URI_PREFIX}, read decode.md and quote the equation behind "
        f"the dominant part.\n\n"
        f"Every number is an analytical model estimate, not a measurement: say so."
    )


PROMPTS = {
    "size_deployment": (Prompt(
        "size_deployment", "Size a deployment for a TPOT target",
        "Find the partition and batch with the most tokens per second per GPU inside a time-per-output-token "
        "target, and explain what bounds it.",
        (PromptArg("model", "Model id (catalog)."), PromptArg("system", "System id (catalog)."),
         PromptArg("tpot_ms", "Largest acceptable time per output token, ms."),
         PromptArg("context", "Decode context in tokens; 4096 when left out.", False),
         PromptArg("framework", "Serving stack id (catalog); the neutral default when left out.", False))),
        _size_deployment),
    "explain_tpot": (Prompt(
        "explain_tpot", "Explain a TPOT",
        "Break one configuration's time per output token into its parts and say what dominates.",
        (PromptArg("model", "Model id (catalog)."), PromptArg("system", "System id (catalog)."),
         PromptArg("batch", "Sequences decoded together per replica."),
         PromptArg("partition", "For example 'TP=8 EP=8'; TP=1 when left out.", False),
         PromptArg("context", "Decode context in tokens; 4096 when left out.", False),
         PromptArg("framework", "Serving stack id (catalog); the neutral default when left out.", False))),
        _explain_tpot),
}


def get_prompt(name: str, args: dict[str, str]) -> tuple[Prompt, str]:
    if name not in PROMPTS:
        raise ToolError(f"no prompt {name!r}; the prompts are {sorted(PROMPTS)}")
    prompt, render = PROMPTS[name]
    missing = [p.name for p in prompt.arguments if p.required and not args.get(p.name)]
    if missing:
        raise ToolError(f"prompt {name!r} needs {missing}")
    unknown = sorted(set(args) - {p.name for p in prompt.arguments})
    if unknown:
        raise ToolError(f"prompt {name!r} has no arguments {unknown}")
    _check_ids(args)
    return prompt, render(args)
