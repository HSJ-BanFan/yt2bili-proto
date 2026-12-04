"""Stateless, newline-delimited JSON-RPC MCP adapter for publishing contracts."""

from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import sys

from .pipeline import publish_flow


_COMMON = {
    "job": {"type": "string", "description": "Existing Job directory name within jobs_root"},
    "jobs_root": {"type": "string"}, "jobs_dir": {"type": "string"},
    "config": {"type": "string"}, "profile": {"type": "string"}, "channel": {"type": "string"},
}
_LIVE = {"exec": {"type": "boolean", "default": False},
         "confirm_public": {"type": "boolean", "default": False},
         "only_substeps": {"type": "array", "items": {"type": "string"}}}


def _tool(name, description, fields):
    return {"name": name, "description": description, "inputSchema": {
        "type": "object", "properties": {**_COMMON, **fields}, "required": ["job"],
        "additionalProperties": False}}


TOOLS = [
    _tool("yt2bili_publish_prepare", "Prepare editable Job publishing contracts.", {
        "emit_context_pack": {"type": "boolean", "default": True},
        "skip_keyframes": {"type": "boolean", "default": False}, "force": {"type": "boolean", "default": False}}),
    _tool("yt2bili_publish_validate", "Validate Job publishing contracts offline.", {}),
    _tool("yt2bili_publish", "Plan upload by default; exec and public release require explicit human authorization.", {
        **_LIVE, "cover_backend": {"type": "string", "enum": ["html_playwright", "pillow_template", "external_gen"]},
        "run_post_publish_after": {"type": "boolean", "default": False}}),
    _tool("yt2bili_post_publish", "Plan resumable post-publish substeps; default exec=false and confirm_public=false.", {
        **_LIVE, "refresh_catalog": {"type": "boolean", "default": False}}),
]
_COMMANDS = {tool["name"]: command for tool, command in zip(
    TOOLS, ("publish-prepare", "publish-validate", "publish", "post-publish"))}
_PROTOCOLS = ("2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25")


def _valid_arguments(tool, arguments):
    """Check only JSON transport shape; domain validation belongs to the service."""
    schema = tool["inputSchema"]
    if not isinstance(arguments, dict) or set(arguments) - schema["properties"].keys():
        return False
    if not set(schema["required"]).issubset(arguments):
        return False
    types = {"string": str, "boolean": bool, "array": list}
    for name, value in arguments.items():
        field = schema["properties"][name]
        if type(value) is not types[field["type"]] or ("enum" in field and value not in field["enum"]):
            return False
        if field["type"] == "array" and any(type(item) is not str for item in value):
            return False
    return True


def call_tool(name, arguments, **injections) -> dict:
    """Resolve configuration once, then delegate entirely to publish_flow."""
    if name not in _COMMANDS:
        raise ValueError("Unknown MCP tool.")
    if not isinstance(arguments, dict):
        raise ValueError("Tool arguments must be an object.")
    command = _COMMANDS[name]
    defaults = {"jobs_dir": str(publish_flow.DEFAULT_JOBS_ROOT), "jobs_root": None, "config": None,
                "profile": None, "channel": None}
    tool = next(tool for tool in TOOLS if tool["name"] == name)
    if not _valid_arguments(tool, arguments):
        raise ValueError("Tool arguments do not match the JSON schema.")
    logs = io.StringIO()
    with contextlib.redirect_stdout(logs), contextlib.redirect_stderr(logs):
        try:
            job_dir, runtime = publish_flow.resolve_publish_job(argparse.Namespace(**(defaults | arguments)))
            options = {key: arguments.get(key, schema["default"]) if "default" in schema else arguments[key]
                       for key, schema in tool["inputSchema"]["properties"].items()
                       if key not in _COMMON and (key in arguments or "default" in schema)}
            function = getattr(publish_flow, command.replace("-", "_"))
            result = function(job_dir, runtime, **options, **injections)
        except Exception:
            result = publish_flow.operation_failed(command, arguments.get("job", ""))
    if logs.getvalue():
        print(publish_flow.sanitize_report(logs.getvalue()), file=sys.stderr)
    return publish_flow.sanitize_report(result)


def handle_jsonrpc_message(message, **injections):
    def error(code, text, identifier=None):
        return {"jsonrpc": "2.0", "id": identifier, "error": {"code": code, "message": text}}

    if (not isinstance(message, dict) or message.get("jsonrpc") != "2.0"
            or not isinstance(message.get("method"), str)
            or ("id" in message and (type(message["id"]) not in (int, str) and message["id"] is not None))):
        return error(-32600, "Invalid Request")
    identifier = message.get("id")
    method = message["method"]
    params = message.get("params", {})
    if "id" not in message:
        return None
    if not isinstance(params, dict):
        return error(-32602, "Invalid params", identifier)
    if method == "initialize":
        requested = params.get("protocolVersion")
        result = {"protocolVersion": requested if requested in _PROTOCOLS else _PROTOCOLS[-1],
                  "capabilities": {"tools": {}}, "serverInfo": {"name": "yt2bili-proto", "version": "0.5.1"}}
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": copy.deepcopy(TOOLS)}
    elif method == "tools/call":
        name, arguments = params.get("name"), params.get("arguments", {})
        if not isinstance(name, str) or name not in _COMMANDS or not isinstance(arguments, dict):
            return error(-32602, "Unknown tool or invalid arguments", identifier)
        tool = next(tool for tool in TOOLS if tool["name"] == name)
        if not _valid_arguments(tool, arguments):
            return error(-32602, "Tool arguments do not match the JSON schema", identifier)
        report = call_tool(name, arguments, **injections)
        result = {"content": [{"type": "text", "text": json.dumps(report, ensure_ascii=True, allow_nan=False)}],
                  "structuredContent": report, "isError": not report.get("ok", False)}
    else:
        return error(-32601, "Method not found", identifier)
    return {"jsonrpc": "2.0", "id": identifier, "result": result}


def run_stdio_server():
    for line in sys.stdin:
        try:
            message = json.loads(line)
        except (ValueError, RecursionError):
            response = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
        else:
            response = handle_jsonrpc_message(message)
        if response is not None:
            print(json.dumps(response, ensure_ascii=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    run_stdio_server()
