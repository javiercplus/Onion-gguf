# Agent Mode (`--agent`) and MCP

`onion-gguf-cli --agent` turns the interactive chat into an autonomous coding
agent with **native tool calling**, an optional **MCP (Model Context Protocol)
stdio client**, and **incremental KV-cache reuse** across tool steps (only the
new suffix after each observation is re-prefilled).

## Enabling agent mode

```bash
./build-cuda/onion-gguf-cli -m model.gguf \
  --agent --auto-approve --workspace ./ \
  --vram-budget 3550 --ram-budget 36000 --kv-type q8_0 --threads 6 \
  -p "Inspect docs/PERF_BENCHMARK.md and summarize the benchmark table."
```

| Flag | Meaning |
|---|---|
| `--agent` | Enable the agent loop (implies `--chat`). Injects the tool schemas into the system prompt and runs autnomously until a final answer or `--max-agent-steps`. |
| `--mcp-config <file>` | Attach MCP servers from a JSON config (see below). |
| `--auto-approve` | Skip the `[y/N/a(lways)]` prompt for side-effecting tools (`bash`, `write_file`, `edit_file`). Without it you are asked before each such call; `a` approves the rest of the session. |
| `--workspace <dir>` | Root directory the file tools are confined to (default: current directory). Paths escaping the workspace are rejected. |
| `--max-agent-steps <N>` | Step budget per task (default `12`). |
| `--tool-timeout-ms <ms>` | Timeout for each `bash` invocation (default `30000`). |

Without `-p`/`--prompt` the agent opens an interactive REPL (`/exit`, `/clear`).
With `-p`, it runs a single task and exits.

## Built-in tools

| Tool | Side effects | Description |
|---|---|---|
| `read_file` | no | Read a workspace file with `offset`/`limit` line window. |
| `write_file` | yes | Create/overwrite a workspace file. |
| `edit_file` | yes | Exact `old_string` → `new_string` replacement. |
| `list_dir` | no | List a workspace directory. |
| `grep_search` | no | Regex search across text files (capped at 200 matches). |
| `bash` | yes | Run a shell command with timeout; returns stdout+stderr+exit code. |

## Native tool-call formats

The parser recognises each model family's native call syntax and separates
`<think>…</think>` reasoning from the call:

- **ChatML / Qwen3 / Qwen4:** `<tool_call>{"name":"…","arguments":{…}}</tool_call>`
- **Ling / Bailing V3:** `<tool_call><function=NAME><parameter=K>V</parameter>…</function></tool_call>`
- **Harmony (gpt-oss):** `to=functions.NAME<|message|>{…}<|call|>`
- Plain JSON: `{"name":"…","arguments":{…}}`

## MCP via stdio

The client speaks **JSON-RPC 2.0 over POSIX pipes** (`fork`/`execvp`/`pipe`):
`initialize` → `notifications/initialized` → `tools/list` (each discovered tool
is added to the registry, preserving its `inputSchema`) → `tools/call`.

A config file uses the standard format:

```json
{
  "mcpServers": {
    "echo-time": {
      "command": "python3",
      "args": ["examples/mcp_echo_time_server.py"]
    }
  }
}
```

A self-contained example server lives at
[`examples/mcp_echo_time_server.py`](../examples/mcp_echo_time_server.py)
(standard library only) exposing `get_current_time` and `get_system_info`.

Try it end-to-end (run from the repository root so the relative path resolves):

```bash
./build-cuda/onion-gguf-cli -m model.gguf \
  --agent --mcp-config examples/mcp-config.json --auto-approve --no-think \
  -p "Call get_current_time and get_system_info, then summarize."
```

MCP tools are treated as side-effecting and require `--auto-approve` (or manual
approval) before execution.

## KV-cache reuse

Each tool result is appended to the history as a `tool` message and the agent
re-prefills only the tokens after the longest retained KV prefix
(`common_prefix_len`). The step summary prints e.g.
`[step: prompt=+117 cached=824 | gen=85 tok]`, showing that 824 prompt tokens
were served from the KV cache instead of being recomputed.
