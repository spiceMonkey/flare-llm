"""FLARE's tools on the Model Context Protocol, over stdio.

`build_server` puts `tools.TOOLS` on the MCP Python SDK's low-level server (`mcp.server.lowlevel.Server`): the
SDK handles the transport, the handshake and version negotiation, request ids, concurrency and
cancellation; the tools' schemas are written out (`schemas.py`), so what a client sees does not move with the SDK's
schema generator, and the tools can be read, tested and called without the SDK (`tools.call_tool`).

A call: the arguments are checked against the tool's input schema, and the first mismatch is refused with its
path; the tool runs in a worker thread; the answer is the structured result plus the same JSON as text, or a tool
error (`isError`) carrying the library's message. The SDK's OpenTelemetry middleware is taken off. The server
serves stdio only and reaches no network.

Resources and prompts come from `content.py`: the modeling documents, listed only when FLARE_MCP_DOCS=1 and the
folder is present (an unknown URI is refused with the specification's resource-not-found code), and two prompts.

The SDK is imported when a server is built, so the rest of the package imports without it.
"""

from __future__ import annotations

from .resolve import ToolError, library_commit

__all__ = ["SERVER_NAME", "SDK_MISSING", "INSTRUCTIONS", "build_server", "run_stdio"]

SERVER_NAME = "flare"
SDK_MISSING = ("the FLARE MCP server needs the MCP Python SDK: "
               "python -m pip install -r requirements-mcp.txt (from the repository root; mcp==2.3.0)")

INSTRUCTIONS = (
    "FLARE is an analytical performance model of LLM inference (decode, prefill, end-to-end serving) on GPU and "
    "accelerator clusters. Every number is a model estimate, not a measurement. Call catalog first: the other "
    "tools take its ids. Times are in ms, memory in GB (decimal), throughput in tokens per second; the unit is in "
    "each field name. The 'default' framework is a neutral roofline without host overhead; a stack id such as "
    "'dynamo_trt' or 'vllm' carries that stack's starting constants, which are not calibrated to any measurement. "
    "A calibration preset (catalog kind=calibration) is a model, system and stack whose constants were fitted to "
    "measured time per output token; pass it as calibration instead of a framework to use them. "
    "When quoting a result, say it is an estimate and give the configuration it is for."
)


def _sdk():
    try:
        import anyio
        import mcp_types
        from mcp.server.lowlevel import Server
    except ImportError as e:
        raise ImportError(SDK_MISSING) from e
    return anyio, mcp_types, Server


def build_server():
    """The MCP server: the tools and the instructions on the SDK's low-level server, not yet serving."""
    anyio, T, Server = _sdk()
    from jsonschema import Draft202012Validator

    from mcp.shared.exceptions import MCPError

    from . import content
    from .tools import TOOLS, call_tool
    from .schemas import ANNOTATIONS

    RESOURCE_NOT_FOUND = -32002  # the specification's code for an unknown resource
    INVALID_PARAMS = -32602

    annotations = T.ToolAnnotations(read_only_hint=ANNOTATIONS["readOnlyHint"],
                                    destructive_hint=ANNOTATIONS["destructiveHint"],
                                    idempotent_hint=ANNOTATIONS["idempotentHint"],
                                    open_world_hint=ANNOTATIONS["openWorldHint"])
    listed = [T.Tool(name=t.name, title=t.title, description=t.description, input_schema=t.input_schema,
                     output_schema=t.output_schema, annotations=annotations) for t in TOOLS]
    validators = {t.name: Draft202012Validator(t.input_schema) for t in TOOLS}

    def error(text: str):
        return T.CallToolResult(content=[T.TextContent(text=text)], is_error=True)

    async def on_list_tools(ctx, params):
        return T.ListToolsResult(tools=listed)

    async def on_call_tool(ctx, params):
        name, args = params.name, dict(params.arguments or {})
        if name not in validators:
            return error(f"no tool {name!r}; the tools are {[t.name for t in TOOLS]}")
        problems = sorted(validators[name].iter_errors(args), key=lambda e: list(e.absolute_path))
        if problems:
            first = problems[0]
            where = "/".join(str(p) for p in first.absolute_path) or "the arguments"
            return error(f"{name}: {where}: {first.message} (the tool's input schema)")
        try:
            result = await anyio.to_thread.run_sync(call_tool, name, args)
        except ToolError as e:
            return error(f"{name}: {e}")
        except Exception as e:  # noqa: BLE001  the server is the user's own: say what failed
            return error(f"{name} failed: {type(e).__name__}: {e}")
        return T.CallToolResult(content=[T.TextContent(text=result.text)], structured_content=result.structured)

    async def on_list_resources(ctx, params):
        return T.ListResourcesResult(resources=[
            T.Resource(uri=d.uri, name=d.name, title=d.title, mime_type="text/markdown", size=d.size,
                       description=f"FLARE modeling document: {d.title}") for d in content.list_docs()])

    async def on_read_resource(ctx, params):
        uri = str(params.uri)
        try:
            text = content.read_doc(uri)
        except KeyError as e:
            raise MCPError(RESOURCE_NOT_FOUND, str(e.args[0]), {"uri": uri}) from None
        return T.ReadResourceResult(contents=[T.TextResourceContents(uri=uri, mime_type="text/markdown",
                                                                     text=text)])

    listed_prompts = [T.Prompt(name=p.name, title=p.title, description=p.description,
                               arguments=[T.PromptArgument(name=a.name, description=a.description,
                                                           required=a.required) for a in p.arguments])
                      for p, _ in content.PROMPTS.values()]

    async def on_list_prompts(ctx, params):
        return T.ListPromptsResult(prompts=listed_prompts)

    async def on_get_prompt(ctx, params):
        try:
            prompt, text = content.get_prompt(params.name, dict(params.arguments or {}))
        except ToolError as e:
            raise MCPError(INVALID_PARAMS, str(e)) from None
        return T.GetPromptResult(description=prompt.description,
                                 messages=[T.PromptMessage(role="user", content=T.TextContent(text=text))])

    server = Server(SERVER_NAME, version=library_commit(), title="FLARE", instructions=INSTRUCTIONS,
                    description="Analytical performance model of LLM inference on GPU and accelerator clusters",
                    on_list_tools=on_list_tools, on_call_tool=on_call_tool,
                    on_list_resources=on_list_resources, on_read_resource=on_read_resource,
                    on_list_prompts=on_list_prompts, on_get_prompt=on_get_prompt)
    server.middleware[:] = [m for m in server.middleware if type(m).__name__ != "OpenTelemetryMiddleware"]
    return server


def run_stdio() -> None:
    """Serve over this process's stdin and stdout until the client closes them."""
    anyio, _, _ = _sdk()
    from mcp.server.stdio import stdio_server

    server = build_server()

    async def serve():
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())

    anyio.run(serve)
