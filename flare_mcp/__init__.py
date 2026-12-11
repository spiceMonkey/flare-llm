"""FLARE on the Model Context Protocol (MCP): an MCP server over the `llm_perf` package.

Run `python -m flare_mcp` from the repository root, in an environment with `requirements-mcp.txt` installed; the
README's MCP section shows how to register it with an MCP client. `llm_perf` never imports this package, and the
Python API is unchanged: the server is a layer over it.
"""
