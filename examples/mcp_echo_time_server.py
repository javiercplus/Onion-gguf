#!/usr/bin/env python3
"""Minimal self-contained MCP server over stdio (JSON-RPC 2.0, one JSON per line).

Standard library only. Exposes two tools:
  - get_current_time  -> current local time (ISO 8601)
  - get_system_info   -> OS / machine / python version summary

This is intended to exercise onion-gguf's `--mcp-config` client end-to-end.
"""
import sys
import json
import datetime
import platform

PROTOCOL_VERSION = "2024-11-05"

TOOLS = [
    {
        "name": "get_current_time",
        "description": "Return the current local date and time in ISO 8601 format.",
        "inputSchema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "get_system_info",
        "description": "Return basic system information (platform, machine, OS, python version).",
        "inputSchema": {"type": "object", "properties": {}, "required": []},
    },
]


def run_tool(name, args):
    if name == "get_current_time":
        return datetime.datetime.now().isoformat(timespec="seconds")
    if name == "get_system_info":
        return "platform=%s; machine=%s; system=%s; python=%s" % (
            platform.platform(),
            platform.machine(),
            platform.system(),
            platform.python_version(),
        )
    raise ValueError("unknown tool: %s" % name)


def handle(msg):
    method = msg.get("method")
    mid = msg.get("id", None)
    params = msg.get("params") or {}

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": mid,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "echo-time", "version": "1.0"},
            },
        }
    if method == "notifications/initialized":
        return None
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": mid, "result": {"tools": TOOLS}}
    if method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") or {}
        try:
            text = run_tool(name, args)
            return {
                "jsonrpc": "2.0",
                "id": mid,
                "result": {"content": [{"type": "text", "text": text}], "isError": False},
            }
        except Exception as exc:  # report tool errors to the client
            return {
                "jsonrpc": "2.0",
                "id": mid,
                "result": {"content": [{"type": "text", "text": str(exc)}], "isError": True},
            }
    if mid is None:
        return None
    return {
        "jsonrpc": "2.0",
        "id": mid,
        "error": {"code": -32601, "message": "Method not found: %s" % method},
    }


def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        resp = handle(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
