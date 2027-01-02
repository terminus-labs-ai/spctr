# SR2 spctr

A full agent runtime powered by [SR2](https://github.com/terminus-labs-ai/sr2) — streaming responses, tool execution, and a polished TUI out of the box.

## What it does

- **Streaming TUI** — responses stream token by token, tool calls are visible as they execute
- **Built-in tools** — `terminal`, `file_read`, `file_write`, `web_search` (SearXNG)
- **Interface system** — `repl` (default) for interactive sessions, `single_shot` for scripting, `tui` for full-screen use, `discord` for a persistent bot
- **SR2 pipeline** — layered context compilation with token budgets, memory, and degradation

## Install

Requires Python 3.12+ and [uv](https://github.com/astral-sh/uv).

Run the newest release, refreshed on every start:

```bash
uvx --refresh-package spctr --refresh-package sr2 --from spctr spctr --help
```

Or install it, and update later with `uv tool upgrade spctr`:

```bash
uv tool install spctr
```

To work on the code, clone the repository. It holds both spctr and [SR2](https://pypi.org/project/sr2/), the context runtime it runs on:

```bash
git clone https://github.com/terminus-labs-ai/spctr
cd spctr
uv sync
```

Every push to `main` that changes package code publishes a new patch release of both packages once the tests pass.

## Configure

Copy the example config and fill in your LLM endpoint:

```bash
cp config.example.yaml my-config.yaml
```

Edit `my-config.yaml` — at minimum set `models.default.model` and `models.default.base_url`.

spctr works with any OpenAI-compatible API (Ollama, LM Studio, vLLM) and hosted providers (OpenAI, Anthropic via LiteLLM).

Long-running interfaces (the Discord bot) re-read the whole config on every
inbound message, so fixing a model or endpoint applies to the next message
without a restart. A few fields still need one — see
[Live reload](docs/CONFIG-REFERENCE.md#live-reload).

## Usage

**Interactive TUI:**
```bash
spctr my-config.yaml --interface tui
```

**Single-shot (pipe-friendly):**
```bash
spctr my-config.yaml "summarise this file"
echo "what is 2+2" | spctr my-config.yaml
```

**Debug pipeline with trace:**
```bash
spctr my-config.yaml --trace "list files in /tmp"
```

### TUI commands

| Command | Action |
|---------|--------|
| `/quit` | Exit |
| `/exit` | Exit |
| `/new` | Start a new session |
| `/help` | Show available commands |
| `/tools` | List registered tools |
| `/history` | Show conversation history |
| `/context` | Show session id, message count and estimated context tokens |
| `/save [path]` | Save session to JSON (default: `~/.spctr/session.json`) |
| `/load <path>` | Load session from JSON |
| `/resume` | List archived sessions, or take one over |
| `/resume more` | Page forward through the last `/resume` listing |
| `/resume back` | Page back through the last `/resume` listing |
| `/model [name]` | List models, or switch the active one |
| `/queue` | List queued messages (typed while a turn is active) |
| `/queue clear` | Discard all queued messages |

Ctrl+C during a response interrupts the current stream and re-prompts.

## Tools

Tools are registered in your config under `agent.tools`. Each tool is a Python class with `name`, `description`, `input_schema`, and an async `__call__`.

| Tool | Description |
|------|-------------|
| `terminal` | Run shell commands, returns stdout+stderr |
| `file_read` | Read a file from disk |
| `file_write` | Write a file to disk, creates parent dirs |
| `web_search` | Search via SearXNG JSON API |

Custom tools follow the same interface — point `class_path` at your class and it's registered automatically.

## Architecture

```
spctr/
  src/spctr/
    agent.py            # Agent — owns history, tool loop, stream_message()
    cli.py              # CLI entry point
    config.py           # SpctrConfig (Pydantic)
    events.py           # AgentEvent types (TextDelta, ToolStart, ToolResult, Done)
    providers.py        # SpctrToolProvider — bridges tool registry into SR2 pipeline
    interfaces/
      single_shot.py    # Non-interactive single-turn interface
      tui.py            # Interactive streaming TUI
    tools/
      registry.py       # ToolRegistry — register, define, execute tools
      builtins/         # Built-in tool implementations
```

spctr owns conversation history, the tool registry, and event translation. SR2 owns the tool execution loop, context compilation, token budgets, and LLM calls. The boundary is `agent.stream_message()` → `sr2.turn()` — SR2 loops internally on tool use, and spctr renders the resulting stream events.

## Development

```bash
uv run pytest          # run all tests
uv run ruff check .    # lint
```

## License

Apache-2.0. See [LICENSE](LICENSE).
